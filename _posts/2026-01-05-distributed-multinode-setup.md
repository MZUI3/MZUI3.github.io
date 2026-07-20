---
title: "[Distributed] 멀티노드 학습 환경 구성: MASTER_ADDR, rendezvous, SLURM 연동"
date: 2026-01-05 20:20:00 +0900
last_modified_at: 2026-04-26 20:05:00 +0900
categories: [PyTorch, Distributed]
tags: [pytorch, distributed, torchrun, rendezvous, multi-node, slurm, elastic, gloo]
description: "서버 2대로 학습을 늘릴 때 torchrun에 어떤 값을 넣어야 하는지 정리한다. 한 컴퓨터에서 torchrun 두 개를 노드 2대처럼 띄워 static rendezvous와 c10d rendezvous가 rank와 MASTER_ADDR을 정하는 방식을 확인하고, 연결 실패 증상, SLURM sbatch 스크립트, 노드 장애 뒤 elastic 재시작까지 다룬다."
---

> - **먼저 읽을 글**: [DP에서 DDP로 옮기기]({% post_url 2025-05-29-pytorch-dp-to-ddp-migration %}), [NCCL·Gloo 백엔드와 hang 디버깅]({% post_url 2025-06-02-distributed-nccl-gloo-debugging %})
> - **다루는 API**: `torchrun --nnodes --node-rank --master-addr --rdzv-backend --rdzv-endpoint`, `RANK`·`LOCAL_RANK`·`GROUP_RANK`, `TCPStore`, `GLOO_SOCKET_IFNAME`, `srun`·`scontrol`
{: .prompt-tip }

> GPU 8장 서버 한 대에서 잘 돌던 `torchrun --nproc-per-node 8 train.py`를 서버 두 대로 늘리려 한다. 두 서버에서 같은 명령을 치면 각자 rank 0~7을 가진 학습이 두 개 따로 돈다. `--nnodes 2`를 붙이면 이번에는 둘 다 아무 출력 없이 10분을 기다리다 timeout으로 죽는다. 이 글에서는 어느 값이 어디로 가야 두 프로세스 묶음이 하나의 작업이 되는지, 연결이 안 될 때 무엇부터 봐야 하는지를 다룬다.

## 1. 용어: node, rank, local_rank, group_rank, master

멀티노드 설정이 헷갈리는 이유는 "몇 번째"를 나타내는 번호가 세 종류이기 때문이다. torchrun 문서(`torch/distributed/run.py` docstring)의 정의를 그대로 옮기면 다음과 같다.

| 이름 | 뜻 | 2노드 × 2프로세스일 때 값 |
|---|---|---|
| node | 물리 서버나 컨테이너 하나. 작업 관리자(SLURM 등)가 다루는 단위 | node 0, node 1 |
| `LOCAL_WORLD_SIZE` | 한 노드에서 띄우는 worker 수. `--nproc-per-node`와 같다 | 2 |
| `WORLD_SIZE` | 작업 전체의 worker 수 | 4 |
| `GROUP_RANK` | worker group(대개 노드)의 번호 | 0, 1 |
| `LOCAL_RANK` | 노드 안에서의 worker 번호. GPU 번호로 쓴다 | 0, 1 |
| `RANK` | 작업 전체에서의 worker 번호. 로그·저장 담당을 정할 때 쓴다 | 0~3 |
| `MASTER_ADDR`·`MASTER_PORT` | rank 0이 있는 호스트와 그 위의 `TCPStore` 포트 | 노드 0의 주소 |

torchrun은 노드마다 하나씩 뜨는 **agent** 프로세스이다. agent는 다른 노드의 agent와 만나 번호를 정하고(이 과정이 rendezvous이다), 그 결과를 환경 변수로 넣어 worker 프로세스를 띄운다. worker 쪽 코드는 `dist.init_process_group(backend)`만 부르면 된다. 기본값인 `env://` 방식이 위 환경 변수를 읽기 때문이다.

![2노드 2프로세스의 rank 배치](/assets/img/posts/distributed-multinode-setup/rank-layout.webp)
_그림 1. 노드 2대에 worker 2개씩 띄우면 RANK는 GROUP_RANK × LOCAL_WORLD_SIZE + LOCAL_RANK가 된다. 모든 worker는 MASTER_ADDR:MASTER_PORT의 TCPStore에서 서로의 주소를 교환한다. (출처: 직접 작성)_

agent가 worker에게 넘기는 환경 변수는 `torch/distributed/elastic/agent/server/local_elastic_agent.py`의 `_start_workers`에 한 덩어리로 적혀 있다.

```python
# local_elastic_agent.py (PyTorch 2.11) 발췌
worker_env = {
    "RANK": str(worker.global_rank),
    "GROUP_RANK": str(worker_group.group_rank),
    "LOCAL_WORLD_SIZE": str(spec.local_world_size),
    "WORLD_SIZE": str(worker.world_size),
    "GROUP_WORLD_SIZE": str(worker_group.group_world_size),
    "MASTER_ADDR": worker_group.master_addr,
    "MASTER_PORT": str(worker_group.master_port),
    "TORCHELASTIC_RESTART_COUNT": str(restart_count),
    "TORCHELASTIC_RUN_ID": spec.rdzv_handler.get_run_id(),
    "TORCHELASTIC_USE_AGENT_STORE": str(use_agent_store),
    ...
}
```

`RANK`를 계산하는 곳은 같은 폴더 `api.py`의 `SimpleElasticAgent._assign_worker_ranks`이다. 각 agent가 자기 `(role, group_rank, local_world_size)`를 store에 쓴다. group rank 0 agent는 이 값을 전부 읽고, 앞 노드들의 worker 수를 누적해 기준 rank를 나눠 준다. 노드마다 worker 수가 같으면 결과는 그림 1의 식과 같다.

## 2. rendezvous 두 가지: static과 c10d

노드끼리 처음 만나는 방법을 rendezvous backend라고 한다. torchrun의 `--rdzv-backend` 기본값은 `static`이고(`run.py`의 `parse_args`), 공식 문서가 멀티노드에 권하는 값은 `c10d`이다.

### 2.1 static: 사람이 노드 번호를 정한다

```bash
# node 0 (주소 10.0.0.1)
torchrun --nnodes 2 --node-rank 0 --nproc-per-node 8 \
         --master-addr 10.0.0.1 --master-port 29500 train.py
# node 1
torchrun --nnodes 2 --node-rank 1 --nproc-per-node 8 \
         --master-addr 10.0.0.1 --master-port 29500 train.py
```

`torch/distributed/elastic/rendezvous/static_tcp_rendezvous.py`의 `StaticTCPRendezvous.next_rendezvous`는 짧다. `--node-rank`가 0인 agent가 `MASTER_ADDR:MASTER_PORT`에 `TCPStore` 서버를 열고(`is_master = self.rank == 0`), 나머지는 클라이언트로 붙는다. group rank는 `--node-rank` 값을 그대로 쓴다. worker가 받는 `MASTER_ADDR`도 `--master-addr` 문자열 그대로이다. `use_agent_store`가 `True`라서 worker는 새 store를 만들지 않고 agent가 연 store에 클라이언트로 붙는다. 그래서 static 방식에서 방화벽에 열어야 할 rendezvous 포트는 `--master-port` 하나이다(집합 통신 자체가 쓰는 포트는 별도이며 4장에서 다룬다).

### 2.2 c10d: 도착한 노드에 번호를 나눠 준다

```bash
# 모든 노드에서 같은 명령
torchrun --nnodes 2 --nproc-per-node 8 \
         --rdzv-backend c10d --rdzv-endpoint 10.0.0.1:29400 --rdzv-id job42 \
         train.py
```

`--node-rank`가 없다. `dynamic_rendezvous.py`의 `DynamicRendezvousHandler`가 `--rdzv-endpoint`의 store에 참가자 목록을 쓴다. 최소 노드 수가 모이면 `last_call_timeout`(기본 30초)만큼 더 기다린 뒤 라운드를 닫으며 group rank를 정한다. endpoint store는 `c10d_rendezvous_backend.py`의 `_create_tcp_store`가 만든다. endpoint 호스트가 자기 주소와 같은 노드(`_matches_machine_hostname`)가 먼저 서버를 열어 보고, 실패하면 클라이언트로 붙는다.

worker가 받는 `MASTER_ADDR`는 endpoint가 아니다. `rendezvous/api.py`의 `RendezvousStoreInfo.build`를 보면 group rank 0 노드가 `local_addr or socket.getfqdn()`을 주소로 쓰고, 포트는 `get_free_port()`로 새로 고른다. 이 차이는 3장 실습 출력에 그대로 나온다.

![static과 c10d rendezvous 비교](/assets/img/posts/distributed-multinode-setup/static-vs-c10d.webp)
_그림 2. static은 사람이 정한 node-rank와 master 주소를 그대로 쓰고, c10d는 endpoint store에서 라운드를 열어 rank를 배정하고 rank 0 노드의 FQDN과 빈 포트를 MASTER_ADDR·MASTER_PORT로 넘긴다. (출처: PyTorch 소스를 바탕으로 직접 작성)_

두 방식을 항목별로 비교한 표이다.

| 항목 | static (`--rdzv-backend static`) | c10d (`--rdzv-backend c10d`) |
|---|---|---|
| 노드별로 다른 인자 | `--node-rank` | 없음(모든 노드 같은 명령) |
| 노드 수 | `--nnodes N` 고정 | `--nnodes MIN:MAX` 범위 가능 |
| worker의 `MASTER_ADDR` | `--master-addr` 값 | rank 0 노드의 FQDN 또는 `--local-addr` |
| worker의 `MASTER_PORT` | `--master-port` 값 | rank 0 노드에서 새로 고른 빈 포트 |
| 노드 장애 뒤 | 작업 전체 실패 | `--max-restarts` 안에서 새 라운드 |
| 외부 서버 | 필요 없음 | 필요 없음(etcd 방식만 따로 필요) |

## 3. 실습: 한 컴퓨터에서 노드 2대 흉내 내기

이 환경에는 서버가 한 대뿐이라 torchrun 두 개를 동시에 띄우고 둘 다 `127.0.0.1`로 서로를 찾게 해서 노드 2대를 흉내 냈다. 각 torchrun은 worker 2개를 띄운다. 통신은 CPU 텐서와 Gloo로 했다. 측정이 아니라 동작 확인 실험이고 로컬 루프백 포트만 썼다.

### 3.1 worker 스크립트

각 worker가 받은 환경 변수는 한데 모아 rank 0이 출력한다. 또 rank를 `all_reduce`로 더해 네 프로세스가 실제로 한 그룹인지 확인한다.

```python
# worker.py
import os, socket, datetime
import winfix  # noqa: F401  (Windows libuv 우회, 3.2절)
import torch
import torch.distributed as dist

KEYS = ["RANK", "LOCAL_RANK", "GROUP_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE",
        "MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT"]

def main():
    env = {k: os.environ.get(k) for k in KEYS}
    dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=60))
    rank, world = dist.get_rank(), dist.get_world_size()

    info = [None] * world
    dist.all_gather_object(info, (rank, os.getpid(), socket.gethostname(), env))
    t = torch.tensor([float(rank)])
    dist.all_reduce(t)  # 0+1+...+(world-1)
    if rank == 0:
        for r, pid, host, e in sorted(info):
            print(f"rank={r} local_rank={e['LOCAL_RANK']} group_rank={e['GROUP_RANK']} "
                  f"world={e['WORLD_SIZE']} local_world={e['LOCAL_WORLD_SIZE']} "
                  f"master={e['MASTER_ADDR']}:{e['MASTER_PORT']} run_id={e['TORCHELASTIC_RUN_ID']} pid={pid}")
        print(f"all_reduce(sum of ranks) = {t.item():.0f}  (기댓값 {world*(world-1)//2})")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

두 "노드"는 드라이버 스크립트 `launch.py`가 `subprocess.Popen`으로 동시에 띄우고, 출력 줄 앞에 `[node0]`·`[node1]`을 붙여 모은다. 터미널 두 개에서 아래 명령을 하나씩 치는 것과 같다.

```bash
# 터미널 1 (node 0)
python trun.py --nnodes 2 --node-rank 0 --nproc-per-node 2 \
       --master-addr 127.0.0.1 --master-port 29534 worker.py
# 터미널 2 (node 1)
python trun.py --nnodes 2 --node-rank 1 --nproc-per-node 2 \
       --master-addr 127.0.0.1 --master-port 29534 worker.py
```

`trun.py`는 3.2절의 Windows 우회를 넣은 torchrun이다. 리눅스에서는 그냥 `torchrun`을 쓰면 된다. 아래 출력에서는 Windows에서만 나는 경고 줄(`SIGHUP` 시그널 처리기 등록 실패, `socket.cpp` 10049 경고, Triton의 CUDA 탐색 경고)과 OMP 안내 배너를 드라이버가 걸렀다. 이 컴퓨터의 호스트 이름은 `<host>`로 가렸다.

### 3.2 Windows에서 먼저 만나는 오류: libuv

우회 없이 `python -m torch.distributed.run`으로 띄우고 `USE_LIBUV=0`까지 넣으면 두 노드 모두 rendezvous 단계에서 죽는다(traceback 중간은 줄였다).

```text
[node1] Traceback (most recent call last):
...
[node1]   File "...\torch\distributed\elastic\rendezvous\static_tcp_rendezvous.py", line 67, in next_rendezvous
[node1]     self._store = TCPStore(  # type: ignore[call-arg]
[node1] torch.distributed.DistStoreError: use_libuv was requested but PyTorch was built without libuv support, run with USE_LIBUV=0 to disable it.
[node0] torch.distributed.DistStoreError: use_libuv was requested but PyTorch was built without libuv support, run with USE_LIBUV=0 to disable it.
[driver] exit codes = [1, 1], elapsed = 6.1s
```

오류 메시지는 `USE_LIBUV=0`을 권하지만 이미 넣은 상태이다. 원인은 소스에 있다. `torch/distributed/rendezvous.py`의 `_get_use_libuv_from_query_dict`는 Windows에서 기본값을 0으로 두고 환경 변수를 읽는다. 하지만 agent 쪽 `StaticTCPRendezvous`와 `c10d_rendezvous_backend._create_tcp_store`는 `TCPStore(...)`를 `use_libuv` 인자 없이 만들어 C++ 기본값(True)을 쓴다. worker 쪽도 torchrun 아래에서는 `_create_c10d_store`의 agent store 분기가 `use_libuv`를 넘기지 않는다. 시리즈 25편에서 찾은 우회와 같은 방식으로, `TCPStore`의 기본값만 바꾼 하위 클래스를 끼워 넣었다.

```python
# winfix.py: Windows torch에는 libuv가 없다. TCPStore 기본값을 use_libuv=False로 바꿔 끼운다
import importlib
import torch.distributed as dist
_Base = dist.TCPStore
class TCPStore(_Base):
    def __init__(self, *a, **k):
        k.setdefault("use_libuv", False)
        super().__init__(*a, **k)
for n in ("torch.distributed.rendezvous",
          "torch.distributed.elastic.rendezvous.static_tcp_rendezvous",
          "torch.distributed.elastic.rendezvous.c10d_rendezvous_backend"):
    importlib.import_module(n).TCPStore = TCPStore
dist.TCPStore = TCPStore   # dynamic_rendezvous는 dist.TCPStore를 부른다

# trun.py: winfix를 먼저 불러 둔 torchrun
import winfix  # noqa: F401
from torch.distributed.run import main
if __name__ == "__main__":
    main()
```

agent만 고치면 worker의 `init_process_group`에서 같은 오류가 다시 난다. worker는 agent와 다른 프로세스이므로 `worker.py` 맨 위에도 `import winfix`를 넣었다. 리눅스 휠은 libuv를 포함하므로 이 절은 Windows에서만 필요하다.

### 3.3 static rendezvous 결과

```text
[node0] rank=0 local_rank=0 group_rank=0 world=4 local_world=2 master=127.0.0.1:29534 run_id=none pid=48876
[node0] rank=1 local_rank=1 group_rank=0 world=4 local_world=2 master=127.0.0.1:29534 run_id=none pid=14432
[node0] rank=2 local_rank=0 group_rank=1 world=4 local_world=2 master=127.0.0.1:29534 run_id=none pid=48480
[node0] rank=3 local_rank=1 group_rank=1 world=4 local_world=2 master=127.0.0.1:29534 run_id=none pid=42356
[node0] all_reduce(sum of ranks) = 6  (기댓값 6)
[driver] exit codes = [0, 0], elapsed = 20.7s
```

`--node-rank 1`로 띄운 쪽의 worker가 rank 2·3을 받았고, `LOCAL_RANK`는 노드마다 0부터 다시 센다. 네 worker 모두 `MASTER_ADDR`로 `--master-addr` 값 `127.0.0.1:29534`를 받았다. `--rdzv-id`를 주지 않아 `run_id`는 기본값 `none`이다. `all_reduce` 합이 6이므로 두 torchrun의 worker 4개가 한 프로세스 그룹으로 묶인 것이 확인된다.

### 3.4 c10d rendezvous 결과

같은 worker를 `--rdzv-backend c10d --rdzv-endpoint 127.0.0.1:29535 --rdzv-id job34`로 띄우고 `--node-rank`는 뺐다.

```text
[node0] rank=0 local_rank=0 group_rank=0 world=4 local_world=2 master=<host>:54239 run_id=job34 pid=49420
[node0] rank=1 local_rank=1 group_rank=0 world=4 local_world=2 master=<host>:54239 run_id=job34 pid=35484
[node0] rank=2 local_rank=0 group_rank=1 world=4 local_world=2 master=<host>:54239 run_id=job34 pid=28288
[node0] rank=3 local_rank=1 group_rank=1 world=4 local_world=2 master=<host>:54239 run_id=job34 pid=37672
[node0] all_reduce(sum of ranks) = 6  (기댓값 6)
[driver] exit codes = [0, 0], elapsed = 25.1s
```

rank 배치는 같지만 `MASTER_ADDR:MASTER_PORT`가 달라졌다. 주소는 endpoint의 `127.0.0.1`이 아니라 이 컴퓨터의 호스트 이름(`socket.getfqdn()`)이고, 포트 54239는 지정한 적 없는 빈 포트이다. 2.2절의 `RendezvousStoreInfo.build` 동작 그대로이다. 실제 클러스터에서는 이 두 가지가 연결 문제의 원인이 된다.

- 호스트 이름이 다른 노드에서 해석되지 않거나 엉뚱한 인터페이스 주소로 풀리면 worker가 rank 0에 붙지 못한다.
- 포트가 실행마다 바뀌므로 방화벽에서 `--rdzv-endpoint` 포트 하나만 열어서는 부족하다.

호스트 이름 대신 주소를 직접 정하려면 `--local-addr`를 준다. 다음은 `--local-addr 127.0.0.1`을 넣고 다시 띄운 결과이다.

```text
[node0] rank=0 local_rank=0 group_rank=0 world=4 local_world=2 master=127.0.0.1:49303 run_id=job34b pid=40084
...
[node0] all_reduce(sum of ranks) = 6  (기댓값 6)
[driver] exit codes = [0, 0], elapsed = 23.1s
```

주소는 바뀌었지만 포트는 여전히 실행마다 새로 고른다(49303). 이 포트는 group rank 0 agent가 띄우는 공유 `TCPStore` 서버의 포트이다(`dynamic_rendezvous.py`의 `_create_tcp_store_server(self._this_node.addr, 0)`). 포트를 고정할 공식 인자는 2.11 기준 torchrun에 없다. 그래서 노드 사이 방화벽은 임시 포트 범위까지 열어 두거나 같은 서브넷 안 통신을 통째로 허용하는 구성이 흔하다.

### 3.5 연결이 안 될 때의 증상 두 가지

설정을 일부러 틀려 실패 모양을 확인했다. 기다리는 시간을 줄이려고 `--rdzv-conf timeout=20`을 주었다(static 기본값은 600초, `static_tcp_rendezvous.py`의 `_default_timeout_seconds`).

**node 1만 포트를 잘못 쓴 경우**(`--master-port 29599`)이다. 클라이언트는 서버가 없는 포트에 20초 동안 접속을 재시도하다 포기하고, 서버는 클라이언트를 기다리다 포기한다(C++ 스택 줄은 뺐다).

```text
[node1] [E1219 16:04:00.000000000 TCPStore.cpp:328] [c10d] TCP client failed to connect/validate to host 127.0.0.1:29599 - timed out (try=0, timeout=20000ms): The client socket has timed out after 20000ms while trying to connect to (127.0.0.1, 29599).
...
[node1] torch.distributed.DistNetworkError: The client socket has timed out after 20000ms while trying to connect to (127.0.0.1, 29599).
[node0] torch.distributed.DistStoreError: Timed out after 21 seconds waiting for clients. 1/2 clients joined.
[driver] exit codes = [1, 1], elapsed = 27.6s
```

`1/2 clients joined`는 서버 자신만 들어왔다는 뜻이다. 방화벽이 막은 경우, `MASTER_ADDR`이 틀린 경우, 다른 노드가 아직 안 뜬 경우가 모두 이 모양이다. 서버 쪽 메시지만 보고는 셋을 구분할 수 없으므로 클라이언트 노드의 로그를 같이 본다.

**두 노드 모두 `--node-rank 0`인 경우**이다. 둘 다 같은 포트에 서버를 열려고 한다. 먼저 뜬 쪽이 포트를 잡고, 늦게 뜬 쪽은 포트 충돌로 죽는다.

```text
[node1] Traceback (most recent call last):
...
[node1]   File "...\torch\distributed\elastic\rendezvous\static_tcp_rendezvous.py", line 67, in next_rendezvous
[node1] UnicodeDecodeError: 'utf-8' codec can't decode byte 0xb0 in position 147: invalid start byte
[node0] torch.distributed.DistStoreError: Timed out after 21 seconds waiting for clients. 1/2 clients joined.
[driver] exit codes = [1, 1], elapsed = 27.5s
```

늦게 뜬 쪽의 오류는 "address already in use"가 아니라 `UnicodeDecodeError`이다. 한국어 Windows가 돌려준 소켓 오류 메시지(CP949)를 UTF-8로 해석하다 실패해서 나온다. 시리즈 25편에서도 같은 증상을 봤다. 리눅스에서는 `EADDRINUSE`가 담긴 `DistNetworkError`가 나온다. 먼저 뜬 쪽은 포트가 틀린 경우와 똑같이 `1/2 clients joined`로 끝난다. 같은 포트에 남아 있는 이전 실행의 좀비 프로세스도 같은 증상을 만든다.

## 4. 네트워크 확인 목록

3장의 실패는 모두 "서로를 찾지 못함"이었다. 실제 노드 2대에서 확인할 항목을 순서대로 적는다. 이 절의 NCCL·InfiniBand 항목은 이 환경(Windows, NCCL 없음)에서 실행하지 못했고 공식 문서를 근거로 정리했다.

### 4.1 이름 해석과 인터페이스

c10d 방식은 rank 0 노드의 `socket.getfqdn()`을 다른 노드에 알려 준다. 이 이름이 어떤 주소로 풀리는지 먼저 본다. 아래는 이 컴퓨터에서 확인한 결과이다(사설 주소는 첫 옥텟만 남겼다).

```python
# netcheck.py 발췌
host = socket.gethostname()
print("getfqdn() == gethostname():", socket.getfqdn() == host)
fams = [(ai[0].name, ai[4][0]) for ai in socket.getaddrinfo("localhost", 29540, type=socket.SOCK_STREAM)]
print("localhost ->", fams)
fams = sorted({ai[4][0].split('.')[0] + ".x.x.x" if ai[0] == socket.AF_INET else "IPv6"
               for ai in socket.getaddrinfo(host, 29540, type=socket.SOCK_STREAM)})
print("hostname ->", fams)

t0 = time.perf_counter()
try:
    dist.TCPStore("127.0.0.1", 29541, is_master=False, timeout=datetime.timedelta(seconds=5))
except Exception as e:
    print(f"{type(e).__name__} after {time.perf_counter()-t0:.1f}s: {str(e).splitlines()[0]}")
```

```text
getfqdn() == gethostname(): True
localhost -> [('AF_INET6', '::1'), ('AF_INET', '127.0.0.1')]
hostname -> ['100.x.x.x', '192.x.x.x', 'IPv6']
DistNetworkError after 5.6s: The client socket has timed out after 5000ms while trying to connect to (127.0.0.1, 29541).
```

세 가지를 읽을 수 있다.

1. `localhost`는 IPv6 `::1`이 먼저 나온다. `MASTER_ADDR=localhost`로 두면 IPv6로 접속을 시도할 수 있으므로 단일 노드에서도 `127.0.0.1`처럼 주소를 쓰는 편이 확실하다.
2. 호스트 이름 하나가 주소 여러 개로 풀린다. 이 컴퓨터는 LAN(192.x)과 VPN(100.x) 인터페이스를 함께 가진다. 클러스터 노드도 관리망·데이터망·InfiniBand처럼 인터페이스가 여럿인 경우가 많다. 이름이 다른 노드에서 닿지 않는 인터페이스로 풀리면 rendezvous는 끝나도 집합 통신이 멈춘다.
3. 서버가 없는 포트에 붙는 클라이언트는 timeout만큼 기다린 뒤 실패한다. 같은 명령을 처음 돌렸을 때는 재시도가 한 번 더 붙어 10.8초가 걸렸다. timeout 값보다 조금 길게 걸릴 수 있다.

### 4.2 통신 인터페이스 고정

rendezvous(`TCPStore`)와 집합 통신(Gloo·NCCL)은 연결을 따로 맺는다. rendezvous가 성공해도 집합 통신이 다른 인터페이스를 고르면 첫 `all_reduce`에서 멈춘다. PyTorch 분산 문서의 "Common environment variables" 절은 인터페이스를 고정하는 변수를 다음처럼 안내한다.

| 변수 | 대상 | 예 |
|---|---|---|
| `GLOO_SOCKET_IFNAME` | Gloo가 쓸 네트워크 인터페이스. 쉼표로 여러 개 가능 | `eth0` |
| `NCCL_SOCKET_IFNAME` | NCCL의 소켓 통신(부트스트랩·TCP 전송) 인터페이스 | `eth0`, `^docker0,lo`(제외) |
| `NCCL_DEBUG=INFO` | NCCL이 고른 인터페이스·전송 방식을 로그로 출력 | `INFO` |
| `NCCL_IB_DISABLE` | InfiniBand 사용 끄기(문제 분리용) | `1` |
| `NCCL_IB_HCA` | 사용할 InfiniBand 장치 지정 | `mlx5_0,mlx5_1` |

NCCL 쪽 변수의 의미는 NVIDIA NCCL 사용자 가이드의 "Environment Variables" 장을 따랐다. `NCCL_SOCKET_IFNAME`의 `^` 접두사는 "이 이름으로 시작하는 인터페이스를 뺀다"는 뜻이다. NCCL은 InfiniBand가 있으면 자동으로 IB/RoCE 전송을 고르므로, 멀티노드 성능이 기대보다 낮으면 `NCCL_DEBUG=INFO` 로그에서 `NET/IB`인지 `NET/Socket`인지부터 확인한다. 이 환경에는 NCCL과 InfiniBand가 없어 이 표의 값은 실행해 보지 못했다.

### 4.3 체크리스트

| 순서 | 확인 | 방법 |
|---|---|---|
| 1 | 모든 노드가 같은 코드·같은 PyTorch·같은 CUDA/NCCL 버전인가 | `python -c "import torch; print(torch.__version__, torch.version.cuda)"` |
| 2 | 다른 노드에서 master 이름이 같은 주소로 풀리는가 | `getent hosts <master>`, `socket.getaddrinfo` |
| 3 | rendezvous 포트에 닿는가 | `nc -zv <master> 29500` (서버를 띄운 뒤) |
| 4 | c10d라면 임시 포트 범위도 열려 있는가 | 3.4절: `MASTER_PORT`가 실행마다 바뀐다 |
| 5 | 집합 통신 인터페이스가 맞는가 | `GLOO_SOCKET_IFNAME`·`NCCL_SOCKET_IFNAME`, `NCCL_DEBUG=INFO` |
| 6 | 이전 실행의 프로세스가 포트를 잡고 있지 않은가 | `ss -ltnp \| grep 29500` |
| 7 | 기다리는 시간을 줄였는가 | `--rdzv-conf timeout=…`(static)·`join_timeout=…`(c10d), `init_process_group(timeout=)` |

7번은 디버깅 단계에서 특히 효과가 크다. static 기본 600초, c10d `join_timeout` 기본 600초를 그대로 두면 설정 하나 틀릴 때마다 10분을 기다린다. hang 자체의 원인을 찾는 방법(어느 rank가 어디서 멈췄는지)은 [NCCL·Gloo 디버깅 글]({% post_url 2025-06-02-distributed-nccl-gloo-debugging %})에서 다뤘다.

## 5. SLURM과 연동하기

이 환경에는 SLURM이 없다. 아래 스크립트는 SLURM 문서와 PyTorch 공식 예제(`pytorch/examples`의 `distributed/ddp-tutorial-series/slurm/sbatch_run.sh`)의 구성을 따라 썼고, 실행해 보지는 않았다.

### 5.1 SLURM 변수와 torchrun 변수

SLURM은 작업 단위(task)마다 환경 변수를 넣는다. `sbatch` 문서의 "OUTPUT ENVIRONMENT VARIABLES"와 `srun` 문서 기준으로 torchrun 변수와 대응시키면 다음과 같다.

| SLURM 변수 | 뜻 | 대응하는 torchrun 쪽 값 |
|---|---|---|
| `SLURM_JOB_NODELIST` | 할당된 노드 목록(압축 표기, 예: `gpu[01-02]`) | `MASTER_ADDR` 후보. `scontrol show hostnames`로 풀어 첫 줄을 쓴다 |
| `SLURM_NNODES` | 노드 수 | `--nnodes` |
| `SLURM_NODEID` | 작업 안에서 이 노드의 번호(0부터) | `--node-rank` (static일 때) |
| `SLURM_JOB_ID` | 작업 ID | `--rdzv-id` |
| `SLURM_NTASKS` | 전체 task 수 | `WORLD_SIZE` (task = 프로세스일 때) |
| `SLURM_PROCID` | 전체 task 중 이 task의 번호 | `RANK` (task = 프로세스일 때) |
| `SLURM_LOCALID` | 노드 안 task 번호 | `LOCAL_RANK` (task = 프로세스일 때) |
| `SLURM_GPUS_ON_NODE` | 이 노드에 할당된 GPU 수 | `--nproc-per-node` |

표에서 세 줄에 붙은 "task = 프로세스일 때"가 두 방식의 갈림길이다.

### 5.2 방식 A: 노드당 task 1개 + torchrun

노드마다 `srun`이 torchrun을 하나씩 띄우고, torchrun이 노드 안 GPU 수만큼 worker를 띄운다. 노드 장애 뒤 elastic 재시작을 쓸 수 있다.

```bash
#!/bin/bash
#SBATCH --job-name=ddp-2node
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1          # 노드당 torchrun 하나
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

# 할당 노드 목록의 첫 노드를 rendezvous endpoint로 쓴다
nodes=( $(scontrol show hostnames "$SLURM_JOB_NODELIST") )
head_node=${nodes[0]}
head_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)
echo "head: $head_node ($head_ip)"

export LOGLEVEL=INFO
export OMP_NUM_THREADS=8
# export NCCL_SOCKET_IFNAME=ib0     # 클러스터 데이터망 인터페이스 이름
# export NCCL_DEBUG=INFO

srun torchrun \
    --nnodes "$SLURM_NNODES" \
    --nproc-per-node "$SLURM_GPUS_ON_NODE" \
    --rdzv-id "$SLURM_JOB_ID" \
    --rdzv-backend c10d \
    --rdzv-endpoint "$head_ip:29500" \
    train.py --config cfg.yaml
```

`--node-rank`를 쓰지 않으므로 노드마다 다른 명령을 만들 필요가 없다. `srun`이 같은 줄을 모든 노드에서 실행한다. `hostname --ip-address`가 주소를 여러 개 돌려주는 노드라면 데이터망 주소를 고르는 처리가 더 필요하다(4.1절의 문제와 같다). 노드 안에서만 이름이 통하는 클러스터라면 `$head_node`를 그대로 써도 된다.

static 방식을 쓰려면 `SLURM_NODEID`를 `--node-rank`로 넘긴다. 이 변수는 노드마다 값이 달라야 하므로 `srun`이 띄운 셸 안에서 풀리도록 작은따옴표로 감싼다.

```bash
srun bash -c 'torchrun --nnodes "$SLURM_NNODES" --node-rank "$SLURM_NODEID" \
    --nproc-per-node 8 --master-addr '"$head_node"' --master-port 29500 train.py'
```

### 5.3 방식 B: GPU당 task 1개, torchrun 없이

`--ntasks-per-node=8`로 SLURM이 직접 프로세스 8개를 띄우게 하고, 학습 코드가 SLURM 변수를 PyTorch 변수로 옮긴다.

```python
# train.py 앞부분 (방식 B)
import os
os.environ.setdefault("RANK", os.environ["SLURM_PROCID"])
os.environ.setdefault("LOCAL_RANK", os.environ["SLURM_LOCALID"])
os.environ.setdefault("WORLD_SIZE", os.environ["SLURM_NTASKS"])
# MASTER_ADDR·MASTER_PORT는 sbatch 스크립트에서 export해 둔다
import torch, torch.distributed as dist
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
```

이 방식에는 agent가 없어서 worker가 죽었을 때 다시 띄우는 기능(`--max-restarts`)도 없다. 재시도는 SLURM의 `--requeue`나 작업 재제출로 한다. 대신 SLURM의 CPU·GPU 바인딩(`--gpu-bind`, `--cpu-bind`)이 프로세스 단위로 그대로 적용된다. 어느 쪽을 쓸지는 클러스터 운영 정책을 따른다. 공식 튜토리얼("Multinode Training")은 방식 A를 쓴다.

## 6. 공유 파일시스템과 노드 장애

### 6.1 체크포인트는 모든 노드가 보는 곳에

멀티노드에서 노드 하나가 죽고 새 노드가 들어오면 새 노드는 이전 노드의 로컬 디스크를 볼 수 없다. 그래서 체크포인트는 NFS·Lustre·오브젝트 스토리지처럼 모든 노드가 같은 경로로 읽는 곳에 둔다. 저장은 rank 0만 하고, 임시 파일에 쓴 뒤 `os.replace`로 바꿔 반쯤 쓴 파일이 남지 않게 한다. 모델이 커서 rank마다 조각을 저장하는 경우와 복원할 때 rank 수가 달라지는 경우는 [분산 체크포인트 글]({% post_url 2026-01-09-pytorch-distributed-checkpoint %})에서 다룬다. 로그·데이터 캐시처럼 노드마다 따로 써도 되는 파일은 로컬 디스크에 두고, 파일 이름에 `RANK`나 노드 이름을 넣어 겹치지 않게 한다.

### 6.2 elastic 재시작 실험

c10d rendezvous에 `--nnodes 1:2 --max-restarts 3`을 주면 노드 하나가 빠져도 남은 노드만으로 새 라운드를 열 수 있다. 확인용 worker는 1초마다 `all_reduce`를 한 번씩 하고, rank 0이 공유 폴더(실험에서는 같은 컴퓨터의 폴더)에 현재 step을 저장한다. 시작할 때 이 파일이 있으면 다음 step부터 이어 간다.

```python
# worker_elastic.py 발췌 (import 줄은 줄였다)
CKPT = os.path.join(os.environ["CKPT_DIR"], "state.json")
TOTAL = 30

def main():
    dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=20))
    rank, world = dist.get_rank(), dist.get_world_size()
    restart = os.environ["TORCHELASTIC_RESTART_COUNT"]
    start = 0
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            start = json.load(f)["step"] + 1
    if rank == 0:
        print(f"[restart={restart}] world_size={world} group_world={os.environ['GROUP_WORLD_SIZE']} "
              f"step {start}부터 시작", flush=True)
    for step in range(start, TOTAL):
        t = torch.ones(1)
        dist.all_reduce(t)
        if rank == 0:
            tmp = CKPT + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"step": step, "world": world}, f)
            os.replace(tmp, CKPT)   # 반쯤 쓴 파일이 남지 않게 원자적 교체
            if step % 5 == 0 or step == TOTAL - 1:
                print(f"[restart={restart}] step={step} all_reduce={t.item():.0f}", flush=True)
        time.sleep(1.0)
    dist.destroy_process_group()
```

```bash
# 두 노드 모두
python trun.py --nnodes 1:2 --nproc-per-node 2 \
    --rdzv-backend c10d --rdzv-endpoint 127.0.0.1:29536 --rdzv-id job34e \
    --local-addr 127.0.0.1 --max-restarts 3 \
    --rdzv-conf last_call_timeout=5,join_timeout=60 worker_elastic.py
```

드라이버는 node0을 먼저 띄우고 3초 뒤 node1을 띄운 다음, 시작 31초 뒤 node1의 프로세스 트리를 `taskkill /T /F`로 강제 종료했다. 결과는 rendezvous store를 어떻게 공유하느냐에 따라 세 가지로 갈렸다.

**시도 1: 두 노드를 동시에 띄우고 endpoint store를 가진 노드를 죽였다.** 동시에 띄운 실행에서는 node1이 endpoint 포트를 먼저 잡았다. 그 node1을 죽이자 남은 node0의 agent도 store 연결이 끊겨 재시작 없이 끝났다(C++ 스택은 뺐다).

```text
[driver] node1 강제 종료 (t=25.0s)
[node0] [W1219 16:04:34.000000000 TCPStore.cpp:106] [c10d] sendBytes failed on SocketImpl(fd=1412, addr=<host>:51318, remote=<host>:29536): Unknown error
...
[node0] torch.distributed.elastic.rendezvous.api.RendezvousConnectionError: The connection to the C10d store has failed. See inner exception for details.
[driver] exit codes = [1, 1], elapsed = 26.6s
```

c10d backend의 rendezvous 상태는 endpoint 호스트의 agent 프로세스 안 `TCPStore`에 있다. 그 노드가 죽으면 rendezvous도 같이 사라진다. 그래서 `--rdzv-endpoint`는 가장 안정적인 노드(대개 SLURM 할당의 첫 노드)를 가리키게 두고, 그 노드의 장애는 elastic으로 견딜 수 없다고 봐야 한다. 이 의존을 없애려면 etcd 같은 외부 rendezvous 서버를 쓴다(`--rdzv-backend etcd-v2`).

**시도 2: node0이 endpoint를 잡게 하고 node1을 죽였다(기본 설정).** agent는 worker 실패를 감지하고 재시작 라운드를 열었다. 하지만 새로 뜬 worker가 `init_process_group` 안에서 Gloo 오류로 죽었다(빌드 경로는 `...`로 줄였다).

```text
[node0] [rank0]: RuntimeError: [...\gloo\transport\uv\unbound_buffer.cc:65] Timed out waiting 20000ms for recv operation to complete
...
[node0]   File "...\torch\distributed\distributed_c10d.py", line 2087, in _new_process_group_helper
[node0]     backend_class = ProcessGroupGloo(
[node0] RuntimeError: [enforce fail at ...\gloo\transport\uv\address.cc:27] sizeof(impl_) == bytes.size(). 136 vs 408
```

c10d 방식의 기본값에서는 group rank 0 agent가 띄운 공유 `TCPStore` 서버를 재시작 라운드에서도 그대로 쓴다(`dynamic_rendezvous.py`가 `_bootstrap_store_info`를 한 번만 만든다). worker 쪽 `rendezvous.py`의 `_create_c10d_store`에는 "We create a new TCPStore for every retry so no need to add prefix for each attempt"라는 주석이 붙어 있다. 공유 store를 다시 쓰면 이 가정이 맞지 않아 이전 라운드의 Gloo 주소 키가 남는 것으로 보인다. 이 해석은 소스를 읽고 세운 추정이다. 키를 직접 덤프해 확인하지는 못했다.

**시도 3: `TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1`을 주고 같은 실험을 했다.** 이 변수를 주면 `use_agent_store`가 `False`가 되고, 라운드마다 worker rank 0이 새 `TCPStore`를 연다. 재시작이 끝까지 성공했다(agent 로그는 필요한 줄만 남기고 빌드 경로는 `...`로 줄였다).

```text
[node1] I1219 16:08:15.839000 15260 torch\distributed\elastic\agent\server\api.py:539]   restart_count=0
[node1] I1219 16:08:15.839000 15260 torch\distributed\elastic\agent\server\api.py:539]   master_port=58017
[node1] I1219 16:08:15.839000 15260 torch\distributed\elastic\agent\server\api.py:539]   group_world_size=2
[node1] I1219 16:08:15.839000 15260 torch\distributed\elastic\agent\server\api.py:539]   global_ranks=[0, 1]
[node0] I1219 16:08:15.839000 44148 torch\distributed\elastic\agent\server\api.py:539]   global_ranks=[2, 3]
[node1] [restart=0] world_size=4 group_world=2 step 0부터 시작
[node1] [restart=0] step=0 all_reduce=4
[node1] [restart=0] step=5 all_reduce=4
[driver] node1 강제 종료 (t=31.0s)
[node1] [restart=0] step=10 all_reduce=4
[node0] [rank2]: RuntimeError: [...\gloo\transport\uv\unbound_buffer.cc:101] Timed out waiting 20000ms for send operation to complete
[node0] [rank3]: RuntimeError: [...\gloo\transport\uv\unbound_buffer.cc:65] Timed out waiting 20000ms for recv operation to complete
[node0] I1219 16:08:58.984000 44148 torch\distributed\elastic\agent\server\api.py:927] [default] Worker group FAILED. 3/3 attempts left; will restart worker group
[node0] I1219 16:09:04.115000 44148 torch\distributed\elastic\agent\server\api.py:539]   restart_count=1
[node0] I1219 16:09:04.115000 44148 torch\distributed\elastic\agent\server\api.py:539]   master_port=58123
[node0] I1219 16:09:04.115000 44148 torch\distributed\elastic\agent\server\api.py:539]   group_world_size=1
[node0] I1219 16:09:04.115000 44148 torch\distributed\elastic\agent\server\api.py:539]   global_ranks=[0, 1]
[node0] [restart=1] world_size=2 group_world=1 step 11부터 시작
[node0] [restart=1] step=15 all_reduce=2
[node0] [restart=1] step=20 all_reduce=2
[node0] [restart=1] step=25 all_reduce=2
[node0] [restart=1] step=29 all_reduce=2
[driver] exit codes = [0, 1], elapsed = 84.7s
```

이 출력에서 볼 것은 다섯 가지이다.

- 먼저 뜬 node0이 endpoint store를 잡았지만, group rank 0은 node1이 받았다(`global_ranks=[0, 1]`). endpoint store를 가진 노드와 rank 0 노드는 다를 수 있다.
- `step=10` 줄은 kill 직후에도 찍혔다. 드라이버의 kill 로그와 worker 출력이 서로 다른 파이프로 들어와 순서가 약간 섞인 것이다.
- node0의 worker는 사라진 상대를 `init_process_group(timeout=20s)` 값만큼 기다린 뒤 실패했다. 이 timeout이 기본값(Gloo 30분)이면 재시작은 그만큼 늦어진다.
- agent는 "3/3 attempts left"로 재시작을 결정하고, 약 5초(`last_call_timeout=5`) 뒤 노드 1개짜리 라운드를 닫았다. world size가 4에서 2로 줄었고, node0의 worker는 rank 2·3에서 0·1로 바뀌었다. `MASTER_PORT`도 58017에서 58123으로 새로 정해졌다.
- 새 worker는 공유 폴더의 체크포인트를 읽어 step 11부터 이어 갔다. node1이 죽기 전에 마지막으로 저장된 step이 10이었다.

![elastic 재시작 타임라인](/assets/img/posts/distributed-multinode-setup/elastic-timeline.webp)
_그림 3. 시도 3의 타임라인이다. node1을 죽인 뒤 node0의 worker가 Gloo timeout으로 실패하고, agent가 노드 1개짜리 라운드를 새로 열어 world=2로 체크포인트부터 이어 간다. 시각은 agent 로그에서 읽었다. (출처: 직접 작성)_

이 실험에서 elastic 학습에 필요한 조건이 드러난다. 학습 코드는 `RANK`와 `WORLD_SIZE`가 재시작마다 바뀐다고 가정해야 한다. 데이터 분할(`DistributedSampler`의 `num_replicas`), 전체 batch 크기, 학습률 스케일이 world size에 묶여 있다면 재시작 뒤 값이 달라진다. 체크포인트는 rank 0의 로컬 디스크가 아니라 남은 노드가 읽을 수 있는 곳에 있어야 한다. 이 두 조건을 못 지키는 학습이라면 `--nnodes`를 고정값으로 두고 노드 장애는 작업 재제출로 처리하는 편이 단순하다.

시리즈 25편은 같은 elastic 재시작을 venv의 `python.exe`(런처 실행 파일) 아래에서 시도했고 성공하지 못했다. 이번 실험은 런처가 없는 Python 실행 파일로 돌렸다. 성공한 조건이 `TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1` 하나인지, 실행 파일 차이도 영향을 줬는지는 이 실험만으로 가리지 못했다.

## 7. 함정과 체크리스트

- **같은 명령에 `--nnodes`만 빠뜨림**: 각 노드가 자기만의 rank 0~N-1로 따로 학습한다. 에러가 나지 않는다. 로그에 찍힌 `WORLD_SIZE`가 노드 수 × GPU 수인지 확인한다.
- **static에서 `--node-rank` 중복**: 두 번째 노드가 포트 충돌로 죽고 첫 노드는 timeout까지 기다린다(3.5절). SLURM에서는 `SLURM_NODEID`를 쓰거나 c10d로 바꾼다.
- **`MASTER_ADDR=localhost`를 멀티노드에서 그대로 씀**: 서버는 node 0에만 있는데 다른 노드는 자기 자신에게 접속하므로 timeout까지 기다리다 실패한다. 단일 노드에서도 IPv6로 풀릴 수 있어 `127.0.0.1`이 확실하다.
- **c10d의 `MASTER_PORT`는 임시 포트**: 방화벽에서 endpoint 포트 하나만 열면 rendezvous는 끝나도 worker 초기화에서 멈춘다(3.4절).
- **인터페이스가 여러 개인 노드**: `GLOO_SOCKET_IFNAME`·`NCCL_SOCKET_IFNAME`으로 데이터망을 고정하고 `NCCL_DEBUG=INFO`로 확인한다.
- **endpoint 노드가 죽으면 작업 전체가 죽는다**: c10d rendezvous 상태는 그 노드의 agent 안에 있다(6.2절 시도 1).
- **elastic 재시작에서 rank와 world size가 바뀐다**: rank에 묶인 파일 이름, 샘플러, batch 크기, 학습률을 재시작마다 다시 계산한다.
- **timeout을 줄여 두고 디버깅한다**: rendezvous와 `init_process_group` 모두 기본값이 10분 이상이다.
- **Windows에서 torchrun**: PyTorch 2.11 Windows 휠은 libuv가 없다. agent와 worker 양쪽에서 `TCPStore(use_libuv=False)`가 되게 해야 한다(3.2절). 포트 충돌은 `UnicodeDecodeError`로 보인다.

## 8. 정리

멀티노드 학습에서 노드마다 정해야 하는 값은 "몇 대가 모이는가"(`--nnodes`), "어디서 만나는가"(`--master-addr`/`--rdzv-endpoint`), "나는 몇 번인가"(static의 `--node-rank`) 세 가지이다. c10d rendezvous는 세 번째를 자동으로 정하고 노드 수 범위와 재시작을 지원한다. 대신 rank 0 노드의 호스트 이름과 임시 포트를 worker에게 넘기므로 이름 해석과 방화벽 범위를 더 넓게 확인해야 한다. 연결 실패는 대부분 `1/2 clients joined` 같은 timeout으로 나타나므로, 클라이언트 쪽 로그와 인터페이스 설정을 같이 본다. SLURM에서는 노드당 torchrun 하나를 `srun`으로 띄우고 `scontrol show hostnames`의 첫 노드를 endpoint로 쓰는 구성이 가장 단순하다. 다음 글은 노드 수가 바뀐 뒤 체크포인트를 다시 읽는 방법을 다루는 [분산 체크포인트와 rank 수가 바뀔 때 복원]({% post_url 2026-01-09-pytorch-distributed-checkpoint %})이다.

## 참고 자료

- PyTorch 문서, torchrun (Elastic Launch): <https://docs.pytorch.org/docs/stable/elastic/run.html>
- PyTorch 문서, Rendezvous: <https://docs.pytorch.org/docs/stable/elastic/rendezvous.html>
- PyTorch 문서, Distributed communication package (Common environment variables): <https://docs.pytorch.org/docs/stable/distributed.html>
- PyTorch 튜토리얼, Multinode Training: <https://docs.pytorch.org/tutorials/intermediate/ddp_series_multinode.html>
- PyTorch 예제, SLURM sbatch 스크립트: <https://github.com/pytorch/examples/tree/main/distributed/ddp-tutorial-series/slurm>
- PyTorch 소스, `torch/distributed/run.py`: <https://github.com/pytorch/pytorch/blob/main/torch/distributed/run.py>
- PyTorch 소스, `torch/distributed/elastic/agent/server/api.py`(`_rendezvous`, `_assign_worker_ranks`): <https://github.com/pytorch/pytorch/blob/main/torch/distributed/elastic/agent/server/api.py>
- PyTorch 소스, `torch/distributed/elastic/agent/server/local_elastic_agent.py`: <https://github.com/pytorch/pytorch/blob/main/torch/distributed/elastic/agent/server/local_elastic_agent.py>
- PyTorch 소스, `torch/distributed/elastic/rendezvous/static_tcp_rendezvous.py`: <https://github.com/pytorch/pytorch/blob/main/torch/distributed/elastic/rendezvous/static_tcp_rendezvous.py>
- PyTorch 소스, `torch/distributed/elastic/rendezvous/dynamic_rendezvous.py`: <https://github.com/pytorch/pytorch/blob/main/torch/distributed/elastic/rendezvous/dynamic_rendezvous.py>
- PyTorch 소스, `torch/distributed/elastic/rendezvous/api.py`(`RendezvousStoreInfo.build`): <https://github.com/pytorch/pytorch/blob/main/torch/distributed/elastic/rendezvous/api.py>
- PyTorch 소스, `torch/distributed/elastic/rendezvous/c10d_rendezvous_backend.py`: <https://github.com/pytorch/pytorch/blob/main/torch/distributed/elastic/rendezvous/c10d_rendezvous_backend.py>
- PyTorch 소스, `torch/distributed/rendezvous.py`(`_create_c10d_store`, `_get_use_libuv_from_query_dict`): <https://github.com/pytorch/pytorch/blob/main/torch/distributed/rendezvous.py>
- NVIDIA NCCL User Guide, Environment Variables: <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
- SLURM 문서, sbatch (OUTPUT ENVIRONMENT VARIABLES): <https://slurm.schedmd.com/sbatch.html>
- SLURM 문서, srun: <https://slurm.schedmd.com/srun.html>
- SLURM 문서, scontrol (`show hostnames`): <https://slurm.schedmd.com/scontrol.html>
