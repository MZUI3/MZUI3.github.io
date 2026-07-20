---
title: "[Distributed] NCCL과 Gloo 백엔드 차이: 분산 학습 hang과 timeout 디버깅"
date: 2025-06-02 22:29:00 +0900
last_modified_at: 2026-04-18 13:30:00 +0900
categories: [PyTorch, Distributed]
tags: [pytorch, distributed, nccl, gloo, debugging, timeout, monitored-barrier, py-spy, flight-recorder]
description: "NCCL·Gloo·MPI 백엔드가 지원하는 장치와 연산을 비교하고, 분산 학습이 에러 없이 멈추는 대표 원인 네 가지를 Gloo 2프로세스로 재현한다. timeout 인자, TORCH_DISTRIBUTED_DEBUG=DETAIL, monitored_barrier, py-spy dump로 어느 rank가 어디서 멈췄는지 찾고, NCCL 전용 도구(watchdog, TORCH_NCCL_ASYNC_ERROR_HANDLING, Flight Recorder)는 공식 문서로 정리한다."
---

> - **먼저 읽을 글**: [집합 통신 정리]({% post_url 2025-05-21-distributed-collective-communication %}), [DP에서 DDP로 옮기기]({% post_url 2025-05-29-pytorch-dp-to-ddp-migration %})
> - **다루는 API**: `init_process_group(timeout=)`, `TORCH_DISTRIBUTED_DEBUG`, `monitored_barrier`, `py-spy dump`, `TORCH_NCCL_ASYNC_ERROR_HANDLING`, `TORCH_FR_BUFFER_SIZE`
{: .prompt-tip }

> 4개 GPU로 돌던 학습이 3,000 step쯤에서 멈췄다. 에러 메시지도 없고 로그도 더 찍히지 않는다. `nvidia-smi`를 보면 GPU 사용률은 100%로 붙어 있는데 step 수는 늘지 않는다. 10분쯤 지나서야 `Watchdog caught collective operation timeout`으로 시작하는 긴 로그와 함께 프로세스가 죽는다. 그 10분 동안 무엇을 봐야 원인을 찾을 수 있는지 이 글에서 정리한다.

[집합 통신 글]({% post_url 2025-05-21-distributed-collective-communication %})은 all-reduce·broadcast 같은 연산이 무엇을 하는지 다뤘다. 이 글은 그 연산이 끝나지 않을 때를 다룬다. 집합 통신은 그룹의 모든 rank가 같은 연산을 같은 순서로, 같은 모양의 텐서로 불러야 끝난다. 하나라도 어긋나면 나머지 rank는 오지 않을 상대를 기다린다. 분산 학습 hang은 대부분 이렇게 생긴다.

먼저 백엔드 세 가지(NCCL, Gloo, MPI)를 비교한다. 다음으로 hang의 대표 원인 네 가지를 Gloo 2프로세스로 재현하고, `timeout`, `TORCH_DISTRIBUTED_DEBUG=DETAIL`, `monitored_barrier`, `py-spy dump`가 각각을 어떻게 보여 주는지 확인한다. 이 환경은 Windows라 NCCL이 없다. NCCL 전용 도구는 측정하지 않고 공식 문서로 정리한다.

## 1. 백엔드 비교: NCCL, Gloo, MPI

`torch.distributed`는 통신을 백엔드(backend)에 맡긴다. `init_process_group("nccl")`의 첫 인자가 백엔드 이름이다. 이 환경에서 쓸 수 있는 백엔드부터 확인했다.

```python
import torch, torch.distributed as dist
from torch.distributed import constants
print("torch", torch.__version__, "| cuda", torch.version.cuda)
print("is_available       :", dist.is_available())
print("is_gloo_available  :", dist.is_gloo_available())
print("is_nccl_available  :", dist.is_nccl_available())
print("is_mpi_available   :", dist.is_mpi_available())
print("is_ucc_available   :", dist.is_ucc_available())
print("default_pg_timeout     :", constants.default_pg_timeout)
print("default_pg_nccl_timeout:", constants.default_pg_nccl_timeout)
print("Backend.default_device_backend_map:", dist.Backend.default_device_backend_map)
```

```text
torch 2.11.0+cu128 | cuda 12.8
is_available       : True
is_gloo_available  : True
is_nccl_available  : False
is_mpi_available   : False
is_ucc_available   : False
default_pg_timeout     : 0:30:00
default_pg_nccl_timeout: None
Backend.default_device_backend_map: {'cpu': 'gloo', 'cuda': 'nccl', 'xpu': 'xccl', 'mps': 'gloo'}
```

Windows용 PyTorch 휠에는 NCCL이 빠져 있다. Gloo만 들어 있고 MPI·UCC도 없다. `default_device_backend_map`은 백엔드 이름 없이 `init_process_group()`을 부를 때 장치별로 고르는 기본값이다. CPU 텐서는 Gloo, CUDA 텐서는 NCCL로 간다. NCCL이 아닌 백엔드의 기본 timeout은 30분이다(`torch/distributed/constants.py`). NCCL 기본 timeout은 C++ 쪽 상수라 NCCL 없이 빌드된 이 환경에서는 `None`으로 나온다. 공식 문서는 NCCL 10분, 나머지 30분이라고 적는다.

NCCL을 억지로 요청하면 초기화 단계에서 바로 실패한다.

```python
import torch.distributed as dist
try:
    dist.init_process_group("nccl", init_method="tcp://127.0.0.1:29518", rank=0, world_size=1)
except Exception as e:
    print(type(e).__name__ + ":", e)
```

```text
D:\pytorch-blog-lab\.venv\Lib\site-packages\torch\distributed\distributed_c10d.py:1788: UserWarning: Attempted to get default timeout for nccl backend, but NCCL support is not compiled
  timeout = _get_default_timeout(backend)
RuntimeError: Distributed package doesn't have NCCL built in
```

### 1.1 지원 연산 표

공식 문서(PyTorch 2.16 문서 기준)의 백엔드별 지원 표를 옮기면 다음과 같다. ✓는 지원, ✘는 미지원, ?는 MPI 구현에 따라 다르다는 뜻이다.

| 연산 | Gloo CPU | Gloo GPU | MPI CPU | MPI GPU | NCCL CPU | NCCL GPU |
|---|---|---|---|---|---|---|
| send / recv | ✓ | ✘ | ✓ | ? | ✘ | ✓ |
| broadcast | ✓ | ✓ | ✓ | ? | ✘ | ✓ |
| all_reduce | ✓ | ✓ | ✓ | ? | ✘ | ✓ |
| reduce | ✓ | ✓ | ✓ | ? | ✘ | ✓ |
| all_gather | ✓ | ✓ | ✓ | ? | ✘ | ✓ |
| gather / scatter | ✓ | ✓ | ✓ | ? | ✘ | ✓ |
| reduce_scatter | ✓ | ✓ | ✘ | ✘ | ✘ | ✓ |
| all_to_all | ✘ | ✘ | ✓ | ? | ✘ | ✓ |
| barrier | ✓ | ✘ | ✓ | ? | ✘ | ✓ |

같은 연산을 이 환경의 Gloo로 직접 돌려 봤다. 프로세스 2개가 GPU 1장을 같이 쓰고, 연산마다 4원소 텐서를 쓴다. CPU 텐서는 9개 연산이 모두 통과했다(`all_to_all`은 목록형 대신 `all_to_all_single`로 확인했다. Gloo가 목록형을 거부하는 것은 [집합 통신 글]({% post_url 2025-05-21-distributed-collective-communication %})에서 확인했다).

```text
cpu  all_reduce         ok
cpu  broadcast          ok
cpu  reduce             ok
cpu  all_gather         ok
cpu  gather             ok
cpu  scatter            ok
cpu  reduce_scatter     ok
cpu  all_to_all_single  ok
cpu  send/recv          ok
```

CUDA 텐서는 결과가 문서와 달랐다. 다음은 연산을 하나씩 따로 띄워 돌린 결과이다.

| CUDA 텐서 + Gloo (Windows, 2.11) | 결과 |
|---|---|
| broadcast | 통과 |
| all_gather | 통과 |
| all_reduce | 프로세스 비정상 종료(exit code 3221225477 = 0xC0000005, 접근 위반) |
| reduce_scatter | 프로세스 비정상 종료(exit code 3221225477) |

`torch.cuda.set_device(0)`을 부른 뒤에도 같았다. 이 Windows 빌드의 Gloo CUDA 경로 문제로 보이지만 원인까지는 확인하지 못했다. 이 환경에서 Gloo로 분산 실험을 할 때는 CPU 텐서로 통신하는 편이 안전하다. 이 글의 실험도 모두 CPU 텐서이다.

### 1.2 무엇을 고르나

공식 문서의 경험칙은 GPU 학습에 NCCL, CPU 학습에 Gloo이다. GPU와 InfiniBand 조합이면 NCCL이 GPUDirect를 지원하는 유일한 백엔드라서 NCCL을 쓰라고 한다. 이더넷 GPU 클러스터에서도 NCCL을 쓰되 문제가 생기면 Gloo로 바꾸라고 적는다. CPU와 InfiniBand 조합은 IP over IB가 있으면 Gloo, 없으면 MPI이다.

| 항목 | NCCL | Gloo | MPI |
|---|---|---|---|
| 만든 곳 | NVIDIA | Meta(Facebook) | 표준(OpenMPI·MPICH 등 구현) |
| 주 대상 | NVIDIA GPU | CPU (일부 GPU 연산) | CPU (CUDA-aware 구현이면 GPU) |
| 플랫폼 | Linux + NVIDIA GPU | Linux·macOS·Windows | PyTorch를 MPI와 함께 직접 빌드해야 함 |
| 전송 경로 | NVLink, PCIe P2P, InfiniBand(GPUDirect RDMA), 소켓 | TCP 소켓(Windows는 libuv 전송) | 구현에 따름 |
| 비동기 실행 | CUDA 스트림에 커널로 올림 | CPU 스레드에서 실행 | 구현에 따름 |
| hang 대응 도구 | watchdog, Flight Recorder, `NCCL_DEBUG` | `monitored_barrier`, timeout 예외 | 구현에 따름 |

NCCL의 통신은 CUDA 커널이다. `dist.all_reduce`는 커널을 스트림에 올리고 바로 돌아온다. 그래서 NCCL hang은 파이썬 스택이 아니라 GPU 커널 안에서 일어난다. 4장의 watchdog 구조도 이 차이에서 나온다. 도입부에서 GPU 사용률이 100%인데 학습이 멈춘 이유도 같다. 상대를 기다리는 NCCL 커널이 GPU에서 계속 돌고 있다.

## 2. hang 재현: 네 가지 대표 원인

재현은 Gloo, CPU 텐서, 프로세스 2개로 했다. 모든 사례에 `timeout=timedelta(seconds=10)`을 걸어 10초 뒤 스스로 끝나게 했고, 바깥에도 셸 `timeout`을 걸었다. 공통 뼈대는 다음과 같다. 출력의 시각은 rank마다 `init_process_group` 직전부터 잰 값이다.

```python
import os, sys, time
from datetime import timedelta
import torch, torch.distributed as dist, torch.multiprocessing as mp

CASE = sys.argv[1]

def log(rank, t0, msg):
    print(f"[rank {rank} | {time.time()-t0:5.1f}s] {msg}", flush=True)

def worker(rank, world, case):
    t0 = time.time()
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29517", rank=rank,
                            world_size=world, timeout=timedelta(seconds=10))
    try:
        ...  # 사례별 코드(아래)
    except Exception as e:
        log(rank, t0, f"{type(e).__name__}: {str(e).splitlines()[0][:300]}")
    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(2, CASE), nprocs=2, join=True)
```

표준 오류에 찍히는 `socket.cpp ... 10049` 경고 두 줄은 Windows 루프백 접속 재시도 메시지이고 결과와 무관해서 아래 출력에서 뺐다.

![hang 원인 네 가지](/assets/img/posts/distributed-nccl-gloo-debugging/hang-causes.webp)
_그림 1. 재현한 네 사례에서 rank별 collective 호출 순서. 상자 하나가 collective 한 번이고, 같은 열의 상자끼리 짝이 된다. (출처: 직접 작성)_

### 2.1 한 rank만 collective를 부른다

가장 흔한 사례이다. rank 0에서만 로그용 loss를 모으는 코드가 들어가 있다.

```python
if case == "skip":
    if rank == 0:
        dist.all_reduce(torch.ones(4)); log(rank, t0, "로그용 all_reduce 끝")
    g = torch.full((4,), float(rank)); dist.all_reduce(g); log(rank, t0, f"grad all_reduce 끝 {g.tolist()}")
```

```text
[rank 0 |   0.2s] 로그용 all_reduce 끝
[rank 1 |   0.0s] grad all_reduce 끝 [2.0, 2.0, 2.0, 2.0]
[rank 0 |  10.2s] RuntimeError: [C:\actions-runner\_work\pytorch\pytorch\pytorch\third_party\gloo\gloo\transport\uv\unbound_buffer.cc:65] Timed out waiting 10000ms for recv operation to complete
```

결과가 두 번 틀렸다. rank 1의 gradient all-reduce는 rank 0의 로그용 all-reduce와 짝이 되어 바로 끝났다. 값은 rank 0의 `ones(4)`와 rank 1의 `1.0`을 더한 2.0이다. 원래 기대한 값은 0과 1을 더한 1.0이다. 에러 없이 틀린 값이 나왔다. 그다음 rank 0의 gradient all-reduce는 짝이 없어서 timeout까지 기다렸다.

Gloo와 NCCL은 collective를 이름이나 줄 번호로 짝짓지 않는다. 각 rank가 부른 순서로 짝짓는다. 같은 종류·같은 크기의 collective가 하나 밀리면 통신 자체는 성공하고 값만 틀린다. hang은 마지막에 남는 하나에서 생긴다.

### 2.2 rank마다 텐서 크기가 다르다

데이터셋 크기가 world size로 나누어떨어지지 않아 마지막 배치 크기가 rank마다 다르거나, 가변 길이 텐서를 그대로 all-reduce하는 경우이다.

```python
elif case == "shape":
    t = torch.ones(4 + rank); dist.all_reduce(t); log(rank, t0, f"끝 {t.tolist()}")
```

```text
W1219 12:15:39.714000 2420 Lib\site-packages\torch\multiprocessing\spawn.py:165] Terminating process 39340 via signal SIGTERM
Traceback (most recent call last):
...
torch.multiprocessing.spawn.ProcessExitedException: process 0 terminated with exit code 3221226505
```

(중간 트레이스백 줄은 `...`로 줄였다.) 이 환경의 Gloo에서는 파이썬 예외조차 없었다. rank 0이 exit code 3221226505(0xC0000409)로 죽었고, `mp.spawn`이 나머지 rank를 SIGTERM으로 정리했다. 어느 rank가 어떤 크기를 보냈는지는 출력 어디에도 없다. 플랫폼과 백엔드에 따라 이 사례는 예외, 비정상 종료, hang 가운데 어느 것으로도 나타날 수 있다. NCCL에서 이 사례가 어떻게 나타나는지는 이 환경에서 확인하지 못했다.

### 2.3 collective 순서가 다르다

조건 분기나 모듈 순회 순서가 rank마다 달라 collective 호출 순서가 엇갈리는 경우이다. 파이썬 `set`을 순회하며 파라미터를 broadcast하는 코드가 대표적이다.

```python
elif case == "order":
    a, b = torch.ones(4), torch.ones(4)
    if rank == 0: dist.all_reduce(a); dist.broadcast(b, src=0)
    else: dist.broadcast(b, src=0); dist.all_reduce(a)
    log(rank, t0, f"끝 a={a.tolist()} b={b.tolist()}")
```

```text
[rank 1 |  10.6s] RuntimeError: [C:\actions-runner\_work\pytorch\pytorch\pytorch\third_party\gloo\gloo\transport\uv\unbound_buffer.cc:65] Timed out waiting 10000ms for recv operation to complete
[rank 0 |  10.5s] RuntimeError: [C:\actions-runner\_work\pytorch\pytorch\pytorch\third_party\gloo\gloo\transport\uv\unbound_buffer.cc:65] Timed out waiting 10000ms for recv operation to complete
```

두 rank 모두 10초 동안 멈췄다가 같은 메시지로 끝났다. 메시지는 "recv가 10초 안에 안 끝났다"는 것뿐이다. 어느 연산끼리 엇갈렸는지는 알려 주지 않는다.

### 2.4 한 rank가 예외로 죽는다

한 rank에서만 데이터 파일이 깨졌거나 OOM이 난 경우이다. 죽은 rank는 예외를 내고 끝나지만 남은 rank는 다음 collective에서 기다린다.

```python
elif case == "crash":
    if rank == 1: raise RuntimeError("rank 1 데이터 로딩 실패")
    dist.all_reduce(torch.ones(4)); log(rank, t0, "끝")
```

```text
[rank 1 |   0.0s] RuntimeError: rank 1 데이터 로딩 실패
[rank 0 |  10.1s] RuntimeError: [C:\actions-runner\_work\pytorch\pytorch\pytorch\third_party\gloo\gloo\transport\uv\unbound_buffer.cc:65] Timed out waiting 10000ms for recv operation to complete
```

`torchrun`으로 띄우면 사정이 조금 다르다. `torchrun`의 elastic agent는 worker 하나가 0이 아닌 코드로 끝나면 나머지 worker도 정리한다(`torch/distributed/elastic/multiprocessing/api.py`의 `SubprocessContext._poll`이 "ALL procs are finished or ANY have failed"일 때 `close()`를 부른다). 같은 사례를 timeout 60초로 바꿔 `torchrun --nproc-per-node 2`로 돌렸다. Windows 휠에는 libuv가 없어서 `TCPStore(use_libuv=False)`로 바꾸는 래퍼를 거쳐 실행했다([DP에서 DDP로 옮기기]({% post_url 2025-05-29-pytorch-dp-to-ddp-migration %})에서 찾은 우회와 같다).

```python
import os, time
from datetime import timedelta
import torch, torch.distributed as dist
dist.init_process_group("gloo", timeout=timedelta(seconds=60))
rank = dist.get_rank(); t0 = time.time()
dist.all_reduce(torch.ones(4))          # 1 step: 정상
if rank == 1:
    raise RuntimeError("rank 1 데이터 로딩 실패")
print(f"[rank {rank}] 두 번째 all_reduce 진입", flush=True)
dist.all_reduce(torch.ones(4))
print(f"[rank {rank}] 끝 {time.time()-t0:.1f}s", flush=True)
```

```text
[rank 0] 두 번째 all_reduce 진입
...
[rank0]: RuntimeError: [C:\actions-runner\_work\pytorch\pytorch\pytorch\third_party\gloo\gloo\transport\uv\unbound_buffer.cc:65] Timed out waiting 60000ms for recv operation to complete
...
Root Cause (first observed failure):
[0]:
  time      : 2026-12-19_12:21:41
  host      : HomePC
  rank      : 1 (local_rank: 1)
  exitcode  : 1 (pid: 38652)
  error_file: <N/A>
  traceback : To enable traceback see: https://pytorch.org/docs/stable/elastic/errors.html
```

(Windows에서 SIGHUP·SIGQUIT 핸들러 등록 실패 경고와 트레이스백 일부를 `...`로 줄였다.) agent는 rank 1의 실패를 12:21:41에 기록했다. 그런데 rank 0은 60초 timeout을 다 채운 뒤에야 끝났고, 전체 실행은 81초가 걸렸다. 이 환경에서는 venv의 `python.exe`가 실제 인터프리터를 자식으로 띄우는 런처라서, agent가 보낸 종료 신호가 런처에만 닿은 것으로 보인다. Linux에서는 agent가 SIGTERM으로 남은 worker를 바로 정리한다. 어느 쪽이든 `Root Cause`에 적힌 rank가 처음 죽은 rank이고, 먼저 볼 로그는 그 rank의 것이다.

### 2.5 정리: 네 사례에서 기본 출력이 알려 준 것

| 사례 | 증상(기본 설정) | 기본 출력으로 알 수 있는 것 |
|---|---|---|
| ① 한 rank만 호출 | 값이 틀리고, 남은 rank가 timeout | timeout이 났다는 것만 |
| ② 텐서 크기 다름 | 이 환경에서는 메시지 없이 비정상 종료 | 거의 없음 |
| ③ 순서 다름 | 두 rank 모두 timeout | timeout이 났다는 것만 |
| ④ 한 rank 예외 | 남은 rank가 timeout | 죽은 rank의 예외(그 rank 로그에만) |

timeout만으로는 "멈췄다"는 사실만 알 수 있다. 어느 rank가 어느 연산에서 엇갈렸는지는 다음 장의 도구로 찾는다.

## 3. 도구: 어느 rank가 어디서 멈췄나

### 3.1 timeout 인자

`init_process_group(timeout=...)`은 collective 하나가 기다리는 최대 시간이다. 기본값은 NCCL 10분, Gloo 30분이다. 공식 문서는 이 시간이 지나면 collective가 비동기로 중단되고 프로세스가 죽는다고 적는다. 2장의 실험은 timeout을 10초로 줄였기 때문에 10초 만에 끝났다. 기본값이었다면 Gloo 사례는 30분 동안 아무 출력 없이 멈춰 있었을 것이다.

timeout을 줄이면 hang을 빨리 알 수 있지만, 너무 줄이면 정상적으로 느린 구간에서 학습이 죽는다. 첫 step의 `torch.compile` 컴파일, rank 0만 하는 체크포인트 저장, 평가 루프가 대표적이다. 이런 구간이 있으면 그 시간보다 넉넉하게 잡는다. 특정 구간만 길게 기다려야 하면 그 구간용 process group을 `new_group(timeout=...)`으로 따로 만드는 방법도 있다.

### 3.2 TORCH_DISTRIBUTED_DEBUG=DETAIL

`TORCH_DISTRIBUTED_DEBUG`는 `OFF`(기본), `INFO`, `DETAIL` 세 단계이다. `DETAIL`이면 `init_process_group`이 백엔드를 `_ProcessGroupWrapper`로 감싼다. PyTorch 2.11의 `torch/distributed/distributed_c10d.py`에서 해당 부분은 다음과 같다(일부).

```python
# Process group wrapper initialization for supported PGs when TORCH_DISTRIBUTED_DEBUG is set
if (
    backend_str in [Backend.GLOO, Backend.NCCL, Backend.XCCL, Backend.UCC]
    or backend_str.upper() in Backend._plugins
):
    # In debug mode and if GLOO is available, wrap in a wrapper PG that
    # enables enhanced collective checking for debuggability.
    if get_debug_level() == DebugLevel.DETAIL:
        ...
            backend_class = _create_process_group_wrapper(
                wrapped_pg=backend_class,
                ...
```

`_create_process_group_wrapper`는 검사 전용 Gloo process group(helper)을 하나 더 만든다. NCCL을 쓰더라도 검사는 이 Gloo helper로 한다. C++ 쪽 `ProcessGroupWrapper`는 collective마다 실제 연산 전에 helper로 두 가지를 한다. 먼저 `monitoredBarrier`로 모든 rank가 도착했는지 보고, 다음으로 각 rank의 collective 지문(`CollectiveFingerPrint`: 순번, 연산 종류, 텐서 모양·dtype·장치)을 모아 비교한다.

![DETAIL 모드의 검사 경로](/assets/img/posts/distributed-nccl-gloo-debugging/detail-wrapper.webp)
_그림 2. DETAIL 모드에서 collective 한 번은 helper Gloo 그룹의 barrier와 지문 비교를 거친 뒤 실제 백엔드로 간다. (출처: PyTorch 소스 `distributed_c10d.py`, `ProcessGroupWrapper.cpp`를 바탕으로 직접 작성)_

2장의 사례 ①~③을 코드는 그대로 두고 `TORCH_DISTRIBUTED_DEBUG=DETAIL`만 붙여 다시 돌렸다. 다음은 사례 ③(순서 다름)의 출력이다(전체 메시지를 찍도록 바꿔 실행했다).

```bash
TORCH_DISTRIBUTED_DEBUG=DETAIL python hang_cases.py order
```

```text
[rank 0 |   0.1s] RuntimeError: Detected mismatch between collectives on ranks. Rank 0 is running collective: CollectiveFingerPrint(SequenceNumber=0, OpType=ALLREDUCE, TensorShape=[4], TensorDtypes=Float, TensorDeviceTypes=TensorOptions(dtype=float (default), device=cpu, layout=Strided (default), requires_grad=false (default), pinned_memory=false (default), memory_format=(nullopt))), but Rank 1 is running collective: CollectiveFingerPrint(SequenceNumber=0, OpType=BROADCAST, TensorShape=[4], TensorDtypes=Float, TensorDeviceTypes=TensorOptions(dtype=float (default), device=cpu, layout=Strided (default), requires_grad=false (default), pinned_memory=false (default), memory_format=(nullopt))).Collectives differ in the following aspects:   Op type: ALLREDUCEvs BROADCAST
[rank 1 |   0.1s] RuntimeError: Detected mismatch between collectives on ranks. Rank 1 is running collective: CollectiveFingerPrint(SequenceNumber=0, OpType=BROADCAST, TensorShape=[4], TensorDtypes=Float, TensorDeviceTypes=TensorOptions(dtype=float (default), device=cpu, layout=Strided (default), requires_grad=false (default), pinned_memory=false (default), memory_format=(nullopt))), but Rank 0 is running collective: CollectiveFingerPrint(SequenceNumber=0, OpType=ALLREDUCE, TensorShape=[4], TensorDtypes=Float, TensorDeviceTypes=TensorOptions(dtype=float (default), device=cpu, layout=Strided (default), requires_grad=false (default), pinned_memory=false (default), memory_format=(nullopt))).Collectives differ in the following aspects:   Op type: ALLREDUCEvs BROADCAST
```

10초 timeout 대신 0.1초 만에 예외가 났다. 메시지에 순번(`SequenceNumber=0`), 각 rank의 연산 종류, 다른 항목(`Op type: ALLREDUCEvs BROADCAST`)이 모두 들어 있다. 사례 ②(크기 다름)는 메시지 없이 죽던 것이 다음 예외로 바뀌었다(마지막 부분만 옮겼다).

```text
Collectives differ in the following aspects:   Tensor Tensor shapes: 4vs 5
```

사례 ①(한 rank만 호출)은 결과가 달랐다.

```text
[rank 1 |   0.1s] grad all_reduce 끝 [2.0, 2.0, 2.0, 2.0]
[rank 0 |   0.1s] 로그용 all_reduce 끝
[rank0]:[E1219 12:18:15.000000000 ProcessGroupGloo.cpp:2708] [Rank 0]: Rank 1 failed to pass monitoredBarrier in 10000 ms
[rank0]:[E1219 12:18:15.000000000 ProcessGroupGloo.cpp:67] [Rank 0]: Ranks 1 failed to pass monitoredBarrier in 10000 ms
[rank 0 |  10.1s] RuntimeError: [Rank 0]: Ranks 1 failed to pass monitoredBarrier in 10000 ms
```

첫 짝은 두 rank 모두 `ALLREDUCE`, 모양 `[4]`, 순번 0이라 지문이 같았다. DETAIL 모드도 이 짝을 정상으로 통과시켰고, rank 1은 여전히 틀린 값 2.0을 받았다. 두 번째 collective에서는 rank 1이 오지 않았고, 이번에는 `Rank 1 failed to pass monitoredBarrier`로 오지 않은 rank의 번호가 나왔다. DETAIL 모드는 "어느 rank가 안 왔는지"와 "무엇이 다른지"를 알려 주지만, 지문이 같은 collective가 엇갈린 경우는 잡지 못한다.

DETAIL 모드를 켜면 collective마다 barrier와 all-gather 비용이 한 번씩 더 든다. 모드별로 all-reduce 시간을 쟀다.

- 조건: Gloo, CPU 텐서 float32, 프로세스 2개, 프로세스당 `torch.set_num_threads(4)`, 워밍업 20회 뒤 200회 반복. 반복마다 `dist.barrier()`로 맞춘 뒤 `time.perf_counter`로 잰 중앙값. 세 모드를 번갈아 2회씩 실행하고 평균했다. 다른 실험과 겹치지 않게 실행했다.

| 텐서 크기 | OFF (ms) | INFO (ms) | DETAIL (ms) |
|---|---|---|---|
| 1 KB (256원소) | 0.516 | **0.497** | 1.595 |
| 256 KB (65,536원소) | **0.637** | 0.652 | 1.730 |
| 4 MB (1,048,576원소) | 22.699 | **22.287** | 26.128 |

![디버그 모드별 all_reduce 시간](/assets/img/posts/distributed-nccl-gloo-debugging/debug-overhead.webp)
_그림 3. DETAIL 모드는 작은 텐서에서 collective 한 번에 약 1.1 ms를 더했다. 4 MB에서는 실행 간 편차(16.1~28.6 ms)가 커서 차이를 말하기 어렵다. (출처: 직접 작성)_

INFO는 OFF와 차이가 없었다. DETAIL은 작은 텐서에서 약 1.1 ms를 더해 3배쯤 느려졌다. 4 MB 행은 두 실행의 OFF 값이 17.7 ms와 27.7 ms로 크게 달라서 비교에 쓰기 어렵다. 이 환경의 Windows 루프백 Gloo는 1 MB 근처부터 시간이 크게 흔들린다([집합 통신 글]({% post_url 2025-05-21-distributed-collective-communication %}) 6장). 이 수치는 원리 확인용이고 클러스터 성능의 근거가 되지 않는다. 다만 collective마다 고정 비용이 붙는 것은 백엔드와 상관없다. DDP는 bucket마다 all-reduce를 부르므로, DETAIL 모드는 재현·디버깅 때만 켠다.

### 3.3 monitored_barrier

DETAIL 모드를 학습 전체에 켜기 부담스러우면, 의심 구간 앞에 `dist.monitored_barrier`를 직접 넣는다. 일반 `barrier`와 달리 rank 0이 다른 rank의 도착을 하나씩 확인하고, timeout 안에 안 온 rank를 예외 메시지에 적는다. 소스의 docstring은 이 함수가 Gloo 백엔드에서만 지원된다고 적고, 코드도 Gloo가 아니면 `ValueError`를 낸다. NCCL로 학습할 때는 확인용 Gloo 그룹을 `dist.new_group(backend="gloo")`로 하나 더 만들어 넘긴다.

rank 1이 데이터 로딩에서 15초 늦는 상황을 만들었다.

```python
elif case == "monitored":
    if rank == 1: time.sleep(15)
    dist.monitored_barrier(timeout=timedelta(seconds=5)); log(rank, t0, "barrier 통과")
```

```text
[rank0]:[E1219 12:17:01.000000000 ProcessGroupGloo.cpp:67] [Rank 0]: Rank 1 failed to pass monitoredBarrier in 5000 ms
[rank 0 |   5.0s] RuntimeError: [Rank 0]: Rank 1 failed to pass monitoredBarrier in 5000 ms
[rank1]:[E1219 12:17:21.000000000 ProcessGroupGloo.cpp:67] Rank 1 successfully reached monitoredBarrier, but received errors while waiting for send/recv from rank 0. Please check rank 0 logs for faulty rank.
```

rank 0은 5초 만에 "rank 1이 안 왔다"고 알렸다. 늦게 도착한 rank 1은 "rank 0 로그를 보라"고 안내한다. 기본값 `wait_all_ranks=False`는 처음 발견한 rank 하나에서 바로 예외를 낸다. rank가 많아 여러 개가 늦을 수 있으면 `wait_all_ranks=True`로 늦은 rank를 모두 모은다.

### 3.4 py-spy dump: 각 rank의 파이썬 스택

timeout까지 기다릴 수 없거나, 이미 멈춘 학습을 살펴봐야 할 때는 각 rank 프로세스의 스택을 그대로 찍는다. [프로파일링 도구 글]({% post_url 2025-03-27-python-profiling-tools %})에서 다룬 `py-spy dump`는 프로세스를 멈추거나 코드를 고치지 않고 현재 스택을 읽는다. 사례 ③을 timeout 40초로 띄우고 12초 뒤 두 rank의 PID로 덤프했다.

```bash
py-spy dump --pid $(cat out/pid_r0.txt)
py-spy dump --pid $(cat out/pid_r1.txt)
```

```text
Process 38944: "C:\Users\qesdf\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe" "-B" "-c" "from multiprocessing.spawn import spawn_main; spawn_main(parent_pid=38808, pipe_handle=1156)" "--multiprocessing-fork"
Python v3.12.13 (C:\Users\qesdf\AppData\Roaming\uv\python\cpython-3.12.13-windows-x86_64-none\python.exe)

Thread 24692 (idle): "MainThread"
    all_reduce (torch\distributed\distributed_c10d.py:3075)
    _exception_logger.<locals>.wrapper (torch\distributed\c10d_logger.py:83)
    train_step (pyspy_target.py:9)
    worker (pyspy_target.py:21)
    _wrap (torch\multiprocessing\spawn.py:87)
    ...
```

```text
Process 51392: "C:\Users\qesdf\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe" "-B" "-c" "from multiprocessing.spawn import spawn_main; spawn_main(parent_pid=38808, pipe_handle=424)" "--multiprocessing-fork"
Python v3.12.13 (C:\Users\qesdf\AppData\Roaming\uv\python\cpython-3.12.13-windows-x86_64-none\python.exe)

Thread 43624 (idle): "MainThread"
    broadcast (torch\distributed\distributed_c10d.py:2974)
    _exception_logger.<locals>.wrapper (torch\distributed\c10d_logger.py:83)
    train_step (pyspy_target.py:12)
    worker (pyspy_target.py:21)
    _wrap (torch\multiprocessing\spawn.py:87)
    ...
```

(`multiprocessing` 부트스트랩 프레임은 `...`로 줄였다.) rank 0은 `pyspy_target.py` 9번 줄의 `all_reduce`, rank 1은 12번 줄의 `broadcast`에서 멈춰 있다. DETAIL 모드나 재시작 없이도 엇갈린 줄 번호가 바로 나온다. 실제 클러스터에서는 노드마다 `pgrep -f train.py`로 PID를 찾아 같은 명령을 돌리고, 스택을 rank별로 나란히 놓고 비교한다. 대부분의 rank가 같은 줄에 있고 한두 rank만 다른 줄에 있으면 그 rank가 원인이다.

Gloo는 collective를 파이썬 스레드에서 끝까지 기다리므로 스택에 멈춘 연산이 그대로 보인다. NCCL은 `all_reduce`가 커널만 올리고 돌아오므로, 파이썬 스택은 다음 동기화 지점(`loss.item()`, `optimizer.step()` 뒤의 `.cpu()` 등)에 서 있는 경우가 많다. NCCL에서는 py-spy가 "멈춘 곳 근처"를 알려 주고, 정확한 collective는 다음 장의 Flight Recorder로 찾는다.

## 4. NCCL 전용 도구 (문서 인용, 이 환경에서는 측정하지 못했다)

이 장의 내용은 Linux + NCCL에서만 동작한다. 이 환경(Windows, GPU 1장)에서는 실행하지 못했고, PyTorch 2.16 공식 문서와 NVIDIA NCCL 문서를 근거로 정리한다. 이 글을 확인한 PyTorch 2.11과 환경 변수 이름·기본값이 다를 수 있다.

### 4.1 watchdog과 TORCH_NCCL_ASYNC_ERROR_HANDLING

NCCL collective는 CUDA 커널이라 파이썬 쪽에서는 기다리는 지점이 없다. 그래서 `ProcessGroupNCCL`은 별도의 watchdog 스레드를 띄워 진행 중인 collective(`WorkNCCL`)가 timeout을 넘겼는지 주기적으로 확인한다. timeout을 넘기면 도입부의 로그를 남긴다. PyTorch 2.11 소스 `ProcessGroupNCCL.cpp`에서 이 메시지는 `"Watchdog caught collective operation timeout: "` 뒤에 `WorkNCCL(SeqNum=..., OpType=..., NumelIn=..., NumelOut=..., Timeout(ms)=...)`와 `" ran for "` 경과 시간 `" milliseconds before timing out."`을 이어 붙여 만든다. 순번(`SeqNum`)은 그 process group에서 몇 번째 collective인지, `NumelIn`·`NumelOut`은 입출력 원소 수이다. 여러 rank의 로그에서 `SeqNum`을 비교하면 어느 rank가 몇 번째 collective에서 뒤처졌는지 알 수 있다.

timeout을 감지한 뒤 무엇을 할지는 `TORCH_NCCL_ASYNC_ERROR_HANDLING`이 정한다.

| 값 | 동작 |
|---|---|
| 0 | 비동기 NCCL 오류를 처리하지 않는다 |
| 1 | NCCL communicator를 중단하고 프로세스를 내린다 |
| 2 | communicator만 중단한다 |
| 3 (기본) | communicator를 중단하지 않고 프로세스를 내린다 |

문서에 따르면 이 값이 비어 있을 때 `torchrun`이 worker에 1을 넣는다. 0으로 두면 timeout이 나도 프로세스가 살아 있어 hang이 끝나지 않는다. `TORCH_NCCL_BLOCKING_WAIT=1`은 `wait()`를 블로킹으로 바꿔, timeout이 watchdog이 아닌 파이썬 호출 지점에서 예외로 나게 한다.

### 4.2 Flight Recorder

Flight Recorder는 rank마다 최근 collective 기록을 고리 버퍼(ring buffer)에 담아 두었다가, timeout이 나면 파일로 내보내는 기능이다. 관련 변수는 문서 기준으로 다음과 같다. `TORCH_FR_*`가 새 이름이고, 옛 이름과 함께 설정하면 `TORCH_FR_*`가 우선한다.

| 변수 | 의미 | 기본값 |
|---|---|---|
| `TORCH_FR_BUFFER_SIZE` (`TORCH_NCCL_TRACE_BUFFER_SIZE`) | 버퍼에 담을 최대 이벤트 수. 0이면 끈다 | 2000 |
| `TORCH_FR_DUMP_ON_TIMEOUT` (`TORCH_NCCL_DUMP_ON_TIMEOUT`) | timeout·실패 때 덤프 | 1 |
| `TORCH_FR_DUMP_TEMP_FILE` (`TORCH_NCCL_DEBUG_INFO_TEMP_FILE`) | 덤프 파일 접두사. 뒤에 rank 번호가 붙는다 | `$XDG_CACHE_HOME/torch/comm_lib_trace_rank_` |
| `TORCH_FR_CPP_STACK` (`TORCH_NCCL_TRACE_CPP_STACK`) | C++ 스택도 기록 | 0 |
| `TORCH_FR_WAIT_TIMEOUT_DUMP_MILSEC` | 덤프에 쓰는 추가 대기 시간(ms) | 15000 |

Flight Recorder 튜토리얼은 `TORCH_NCCL_DUMP_ON_TIMEOUT` 기본값을 false로, 덤프 접두사 기본값을 `/tmp/nccl_trace_rank_`로 적어 환경 변수 문서와 다르다. 실제로 쓸 때는 두 값을 명시해서 설정한다. 모은 덤프는 분석기로 rank끼리 대조한다. PyTorch 2.11 휠에도 분석기 소스가 `torch/distributed/flight_recorder/fr_trace.py`로 들어 있다.

```bash
# 문서의 사용 예(이 환경에서는 실행하지 못했다)
export TORCH_FR_BUFFER_SIZE=2000
export TORCH_FR_DUMP_ON_TIMEOUT=1
export TORCH_FR_DUMP_TEMP_FILE=/shared/fr/trace_
torchrun --nnodes 1 --nproc-per-node 8 train.py
# timeout 뒤 모든 rank의 덤프를 한 폴더에 모아 분석
torchfrtrace --prefix "trace_" /shared/fr/
```

분석기는 rank별 기록에서 순번이 처음 어긋나는 collective와 그 collective에 오지 않은 rank를 찾아 준다. DETAIL 모드가 collective마다 rank끼리 지문을 비교한다면, Flight Recorder는 멈춘 뒤에 기록을 비교한다. 문서 기준 버퍼 기본값이 2000이라 NCCL 백엔드에서는 따로 켜지 않아도 기록된다.

### 4.3 NCCL_DEBUG

`NCCL_DEBUG`는 PyTorch가 아니라 NCCL 라이브러리의 로그 단계이다. NVIDIA 문서 기준 값은 `VERSION`, `WARN`, `INFO`, `TRACE`이고(2.32부터 `ATTN` 추가), `INFO`면 communicator 초기화 때 고른 전송 경로(NVLink, P2P, SHM, NET/IB, NET/Socket)와 토폴로지가 찍힌다. `NCCL_DEBUG_SUBSYS`로 `INIT,NET`처럼 하위 시스템을 고르고, `NCCL_DEBUG_FILE=nccl.%h.%p.log`로 호스트·PID별 파일에 나눠 쓴다. hang 디버깅에서 이 로그는 초기화 단계에서 멈출 때 쓸모 있다. 방화벽, 잘못된 네트워크 인터페이스(`NCCL_SOCKET_IFNAME`), 노드 간 InfiniBand 설정 문제는 첫 collective 전 `init` 단계 로그에서 드러난다. 멀티노드 환경 변수는 [멀티노드 학습 환경 구성]({% post_url 2026-01-05-distributed-multinode-setup %})에서 다룬다.

## 5. 함정과 체크리스트

### 5.1 멈췄을 때 보는 순서

1. **처음 죽은 rank가 있는가**: `torchrun`의 `Root Cause`, 각 rank 로그의 첫 예외를 본다. 한 rank의 OOM·데이터 오류가 나머지 rank의 hang으로 보이는 경우가 가장 흔하다(사례 ④).
2. **모든 rank의 스택**: `py-spy dump`로 rank별 스택을 모아 줄 번호를 비교한다. 혼자 다른 줄에 있는 rank가 원인이다(3.4절).
3. **재현할 수 있으면 DETAIL 모드**: `TORCH_DISTRIBUTED_DEBUG=DETAIL`로 다시 돌려 연산 종류·모양 불일치를 메시지로 받는다(3.2절).
4. **의심 구간 앞에 monitored_barrier**: 특정 구간에서 어느 rank가 늦는지 좁힌다(3.3절).
5. **NCCL이면 watchdog 로그와 Flight Recorder**: `SeqNum`을 rank끼리 비교한다(4장).

### 5.2 코드에서 흔한 원인

- `if rank == 0:` 안의 collective: 로그용 `all_reduce`, rank 0만 부르는 평가 함수 안의 `barrier`, rank 0만 `state_dict()`를 모으는 코드(FSDP의 `state_dict`는 내부에서 all-gather를 부른다). 사례 ①처럼 값이 틀린 채 한 step 밀리고 나중에 멈춘다.
- rank마다 다른 반복 횟수: `DistributedSampler` 없이 데이터를 나눠 rank마다 배치 수가 다르거나, `drop_last=False`로 마지막 배치 유무가 다르다. 한 rank가 epoch을 먼저 끝내고 나머지는 다음 all-reduce에서 기다린다. DDP는 `Join` 컨텍스트 매니저로 이 경우를 처리한다.
- rank마다 다른 텐서 크기: 가변 길이 출력을 그대로 `all_gather`한다. 크기를 먼저 all-gather하고 최대 크기로 패딩한다(사례 ②).
- 순서가 정해지지 않은 순회: `set`, 정렬하지 않은 `dict` 키, `os.listdir` 결과 순서대로 파라미터별 collective를 부른다(사례 ③).
- 조건부로 쓰이는 파라미터: 모델의 일부 분기가 rank마다 다르게 쓰이면 DDP의 bucket all-reduce 순서가 어긋난다. `find_unused_parameters`는 [no_sync 글]({% post_url 2025-07-26-pytorch-ddp-no-sync-accumulation %})에서 다룬다.
- 정상적으로 느린 구간보다 짧은 timeout: 첫 step 컴파일, 큰 체크포인트 저장 중에 다른 rank가 timeout으로 죽는다. 그 구간 시간보다 넉넉하게 잡는다.

### 5.3 체크리스트

- [ ] `init_process_group`에 학습 특성에 맞는 `timeout`을 명시했는가(기본 NCCL 10분, Gloo 30분)
- [ ] `if rank == 0:` 블록 안에 collective가 없는가
- [ ] 모든 rank의 step 수와 배치 크기가 같은가(`DistributedSampler`, `drop_last`)
- [ ] collective를 부르는 반복문의 순회 순서가 모든 rank에서 같은가
- [ ] hang이 재현되면 `TORCH_DISTRIBUTED_DEBUG=DETAIL`로 다시 돌렸는가(운영 학습에서는 끈다)
- [ ] 멈춘 학습을 죽이기 전에 모든 rank의 `py-spy dump`를 남겼는가
- [ ] NCCL이면 `TORCH_NCCL_ASYNC_ERROR_HANDLING`이 0이 아닌가, Flight Recorder 덤프 경로가 공유 디스크인가
- [ ] Windows에서 Gloo로 실험하면 CUDA 텐서 대신 CPU 텐서로 통신하는가

## 6. 정리

- NCCL은 NVIDIA GPU용 Linux 백엔드이고 통신을 CUDA 커널로 돌린다. Gloo는 CPU 중심이고 Windows에서도 동작한다. 이 환경의 Windows 휠에는 Gloo만 있고, CUDA 텐서의 Gloo `all_reduce`·`reduce_scatter`는 접근 위반으로 죽었다.
- collective는 rank별 호출 순서로 짝지어진다. 한 rank만 부르기, 크기 다름, 순서 다름, 한 rank 예외의 네 사례를 재현했다. 기본 설정에서는 죽은 rank의 로그를 빼면 "10000ms timeout"이나 비정상 종료만 보이고, 원인을 알려 주는 출력이 없었다. 한 rank만 부른 사례는 hang 전에 틀린 값(1.0 대신 2.0)을 먼저 냈다.
- `TORCH_DISTRIBUTED_DEBUG=DETAIL`은 연산 종류·모양 불일치를 0.1초 만에 메시지로 잡았고, 오지 않은 rank의 번호도 알려 줬다. 지문이 같은 collective가 엇갈린 경우는 잡지 못했다. 작은 all-reduce에 약 1.1 ms가 더 붙었다.
- `monitored_barrier`는 늦은 rank를 지목하고, `py-spy dump`는 재시작 없이 rank별로 멈춘 줄을 보여 줬다.
- NCCL에서는 watchdog 로그의 `SeqNum`, `TORCH_NCCL_ASYNC_ERROR_HANDLING`, Flight Recorder 덤프가 같은 역할을 한다(문서 인용, 측정하지 못했다).

다음 글 [find_unused_parameters와 no_sync()]({% post_url 2025-07-26-pytorch-ddp-no-sync-accumulation %})는 DDP에서 쓰이지 않는 파라미터가 bucket all-reduce를 멈추게 하는 경우와, gradient accumulation에서 통신을 건너뛰는 `no_sync()`를 다룬다.

## 참고 자료

- PyTorch 문서, Distributed communication package (Backends, `init_process_group`, Debugging `torch.distributed` applications): <https://docs.pytorch.org/docs/stable/distributed.html>
- PyTorch 문서, PYTORCH ProcessGroupNCCL Environment Variables: <https://docs.pytorch.org/docs/stable/torch_nccl_environment_variables.html>
- PyTorch 튜토리얼, Flight Recorder for Debugging Stuck Jobs: <https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html>
- PyTorch 소스, `torch/distributed/distributed_c10d.py` (`monitored_barrier`, `_create_process_group_wrapper`): <https://github.com/pytorch/pytorch/blob/main/torch/distributed/distributed_c10d.py>
- PyTorch 소스, `torch/distributed/constants.py`: <https://github.com/pytorch/pytorch/blob/main/torch/distributed/constants.py>
- PyTorch 소스, `torch/csrc/distributed/c10d/ProcessGroupWrapper.cpp`: <https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupWrapper.cpp>
- PyTorch 소스, `torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp` (watchdog): <https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp>
- PyTorch 소스, `torch/distributed/elastic/multiprocessing/api.py`: <https://github.com/pytorch/pytorch/blob/main/torch/distributed/elastic/multiprocessing/api.py>
- PyTorch 소스, `torch/distributed/flight_recorder/fr_trace.py`: <https://github.com/pytorch/pytorch/blob/main/torch/distributed/flight_recorder/fr_trace.py>
- NVIDIA NCCL User Guide, Environment Variables: <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
- py-spy: <https://github.com/benfred/py-spy>
