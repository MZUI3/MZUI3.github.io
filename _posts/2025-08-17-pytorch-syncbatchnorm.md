---
title: "[Distributed] SyncBatchNorm: 언제 필요하고 무엇을 동기화하나"
date: 2025-08-17 11:59:00 +0900
last_modified_at: 2026-04-18 13:30:00 +0900
categories: [PyTorch, Distributed]
tags: [pytorch, distributed, syncbatchnorm, batchnorm, ddp, groupnorm, gloo]
description: "DDP에서 일반 BatchNorm은 rank마다 자기 배치로만 통계를 낸다. SyncBatchNorm이 forward에서 all_gather하는 mean·invstd·count와 backward에서 all_reduce하는 두 기울기 합을 소스로 확인하고, 전체 배치 BN과 결과가 같은지, GPU당 배치가 작을 때 정확도와 통신 비용이 어떻게 달라지는지 측정한다."
math: true
---

> - **먼저 읽을 글**: [DistributedDataParallel 동작 원리]({% post_url 2025-05-26-pytorch-ddp-internals %}), [집합 통신 정리]({% post_url 2025-05-21-distributed-collective-communication %})
> - **다루는 API**: `torch.nn.SyncBatchNorm`, `SyncBatchNorm.convert_sync_batchnorm`, `DistributedDataParallel(broadcast_buffers=...)`, `torch.nn.GroupNorm`, `torchvision.ops.FrozenBatchNorm2d`
{: .prompt-tip }

> 검출 모델을 GPU 8장으로 학습한다. 이미지가 커서 GPU당 2장밖에 올라가지 않는다. 전체 배치는 16이니 BatchNorm에도 문제가 없을 것이라 생각했다. 학습 loss는 잘 내려가는데 `model.eval()`로 바꾸면 검증 성능이 학습 중 성능보다 한참 낮다. DDP는 기울기만 평균할 뿐, BatchNorm은 GPU마다 이미지 2장으로 평균과 분산을 계산하고 있었다.

## 1. DDP에서 일반 BatchNorm은 rank별 통계를 쓴다

BatchNorm은 학습 모드에서 배치의 채널별 평균 $$\mu$$와 분산 $$\sigma^2$$로 정규화하고, 같은 값을 지수 이동 평균으로 `running_mean`·`running_var` 버퍼에 쌓는다. 평가 모드에서는 이 버퍼로 정규화한다([Normalization 정리]({% post_url 2025-06-26-normalization %})).

$$
y = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}\,\gamma + \beta,\qquad \hat\mu \leftarrow (1-m)\hat\mu + m\,\mu_B
$$

DDP는 모델 사본을 rank마다 두고 데이터만 나눈다. 기울기는 backward에서 all-reduce로 평균하지만, BatchNorm의 forward는 각 rank 안에서 끝난다. 그래서 GPU가 8장이고 GPU당 배치가 2이면 정규화에 쓰는 $$\mu_B, \sigma_B^2$$는 전체 배치 16이 아니라 이미지 2장에서 나온다. 기울기 동기화와 통계 동기화는 별개이다.

버퍼는 따로 처리된다. `DistributedDataParallel`의 `broadcast_buffers` 기본값은 `True`이다. 이때 DDP는 forward를 시작할 때마다 rank 0의 버퍼를 다른 rank로 broadcast한다(`torch/nn/parallel/distributed.py`의 `_check_sync_bufs_pre_fwd`, `_sync_buffers`). 아래 실험은 GPU 1장에 프로세스 2개를 띄우고 rank 1에만 평균이 2만큼 큰 입력을 넣었다(`exp2_ddp_buffers.py`, 준비 부분 생략).

```python
net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8)).cuda()
if sync:
    net = nn.SyncBatchNorm.convert_sync_batchnorm(net)
model = DDP(net, device_ids=[0], broadcast_buffers=True)
model.register_comm_hook(None, gloo_cuda_shim.ddp_cpu_allreduce_hook)  # 3장 참고
bn = model.module[1]
g = torch.Generator(device="cuda").manual_seed(rank)
for step in range(2):
    x = torch.randn(4, 3, 16, 16, device="cuda", generator=g) + 2.0 * rank
    model(x).sum().backward()
    show(f"step {step} forward 뒤", rank, world, bn)
model.eval()
with torch.no_grad():
    model(torch.zeros(1, 3, 16, 16, device="cuda"))  # eval forward 시작에도 broadcast
show("eval forward 뒤", rank, world, bn)
```

```text
--- BatchNorm2d: BatchNorm2d ---
step 0 forward 뒤             rank 0: running_mean=[-0.015, -0.011, 0.016]
step 0 forward 뒤             rank 1: running_mean=[-0.026, -0.086, 0.042]
step 1 forward 뒤             rank 0: running_mean=[-0.029, -0.023, 0.03]
step 1 forward 뒤             rank 1: running_mean=[-0.04, -0.101, 0.053]
eval forward 뒤               rank 0: running_mean=[-0.029, -0.023, 0.03]
eval forward 뒤               rank 1: running_mean=[-0.029, -0.023, 0.03]
--- SyncBatchNorm: SyncBatchNorm ---
step 0 forward 뒤             rank 0: running_mean=[-0.021, -0.049, 0.029]
step 0 forward 뒤             rank 1: running_mean=[-0.021, -0.049, 0.029]
step 1 forward 뒤             rank 0: running_mean=[-0.039, -0.096, 0.053]
step 1 forward 뒤             rank 1: running_mean=[-0.039, -0.096, 0.053]
eval forward 뒤               rank 0: running_mean=[-0.039, -0.096, 0.053]
eval forward 뒤               rank 1: running_mean=[-0.039, -0.096, 0.053]
```

일반 BN에서는 forward가 끝날 때마다 두 rank의 버퍼가 다르다. step 1의 rank 0 값(-0.029)은 rank 0의 step 0 값(-0.015)에서 이어진다. step 1 forward를 시작할 때 rank 1의 버퍼가 rank 0 값으로 덮어써지고, 그 위에 rank 1이 자기 배치로 낸 통계가 한 번 더해진다. 평가 forward를 시작할 때도 broadcast가 일어나 두 rank는 rank 0의 버퍼로 맞춰진다. 결과적으로 평가에 쓰는 버퍼는 rank 0이 본 배치만으로 쌓은 이동 평균이다. 다른 rank의 데이터는 버퍼에 남지 않는다.

SyncBatchNorm에서는 매 step 두 rank의 버퍼가 같고, 값은 두 rank의 배치를 합친 통계에서 나온다.

## 2. SyncBatchNorm이 동기화하는 것

### 2.1 모듈: 언제 동기화하는가

`torch/nn/modules/batchnorm.py`의 `SyncBatchNorm.forward`는 다음 조건을 모두 만족할 때만 동기화 경로로 간다(PyTorch 2.11 기준).

- 학습 모드이다(`self.training`이 `True`). `model.eval()`에서는 동기화하지 않는다.
- `torch.distributed`가 초기화되어 있다.
- process group의 world size가 2 이상이다.

조건을 만족하지 않으면 일반 `F.batch_norm`으로 돌아간다. 조건을 만족하면 입력 장치를 검사하고, `cuda`·`hpu`·`xpu`·PrivateUse1 장치가 아니면 `ValueError`를 낸다. CPU 학습에서는 SyncBatchNorm을 쓸 수 없다. 통과하면 `torch/nn/modules/_functions.py`의 autograd Function `SyncBatchNorm.apply`를 부른다. 공식 문서는 SyncBatchNorm이 "프로세스당 GPU 1장인 DDP"만 지원한다고 적고 있다.

### 2.2 forward: mean·invstd·count를 all_gather한다

`_functions.py`의 `SyncBatchNorm.forward`는 네 단계이다.

1. `torch.batch_norm_stats(input, eps)`로 rank 로컬의 채널별 평균 `mean`과 `invstd` $$=1/\sqrt{\sigma^2+\epsilon}$$를 구한다. 둘 다 길이 $$C$$이다.
2. 로컬 원소 수 `count` $$=N\cdot H\cdot W$$를 붙여 길이 $$2C+1$$ 텐서 하나로 만든다(`torch.cat([mean, invstd, count])`).
3. 이 텐서를 all_gather해 `world_size × (2C+1)` 행렬을 받는다. Gloo가 아니면 `all_gather_into_tensor`, Gloo면 목록형 `all_gather`를 쓴다.
4. `torch.batch_norm_gather_stats_with_counts`가 rank별 통계를 count로 가중해 전체 평균과 invstd를 계산하고, 같은 함수 안에서 `running_mean`·`running_var`를 갱신한다. 마지막으로 `torch.batch_norm_elemt`가 로컬 입력을 전체 통계로 정규화한다.

SyncBN을 "합과 제곱합을 모은다"고 설명하는 경우가 있지만, 2.11 소스가 실제로 보내는 값은 평균·invstd·count이다. 소스 주석은 all_reduce 대신 all_gather를 쓰는 이유를 "rank마다 count가 다를 수 있어 단순 all-reduce로는 정확한 결과가 나오지 않는다"고 설명한다. 평균과 invstd는 count로 가중해야 합칠 수 있으므로 rank별 값을 모두 받아야 한다. rank $$r$$의 원소 수를 $$n_r$$, 평균을 $$\mu_r$$, 분산을 $$\sigma_r^2$$라 하면 전체 통계는 다음과 같다.

$$
n = \sum_r n_r,\qquad \mu = \frac{1}{n}\sum_r n_r \mu_r,\qquad \sigma^2 = \frac{1}{n}\sum_r n_r\left(\sigma_r^2 + (\mu_r - \mu)^2\right)
$$

`running_var`에는 $$n$$으로 나눈 분산에 $$n/(n-1)$$을 곱한 불편 추정값이 들어간다. 여기서 $$n$$은 전체 원소 수이다. 3장의 실험에서 SyncBN의 `running_var`가 전체 배치 BN과 같게 나오는 것으로 이 처리를 확인할 수 있다.

count를 함께 보내면 빈 입력도 처리할 수 있다. 입력이 비어 있는 rank는 0으로 채운 $$2C+1$$ 텐서를 보내고, 받는 쪽은 `count_all >= 1`인 행만 남긴다. 빈 rank도 all_gather에 참여해야 다른 rank가 멈추지 않는다. 이 마스크 인덱싱은 결과 모양이 값에 따라 달라지므로 CPU와 GPU를 한 번 동기화한다. 소스 주석에는 이 동기화가 CUDA Graph 캡처를 깨뜨린다고 적혀 있고, 코드는 캡처 중에 마스크 단계를 건너뛴다.

### 2.3 backward: 두 기울기 합을 all_reduce한다

BN의 입력 기울기는 배치 전체에 걸친 두 합에 의존한다.

$$
\frac{\partial L}{\partial x_i} = \frac{\gamma\,\mathrm{invstd}}{n}\left(n\,\frac{\partial L}{\partial y_i} - \sum_j \frac{\partial L}{\partial y_j} - \hat x_i \sum_j \frac{\partial L}{\partial y_j}\,\hat x_j\right)
$$

`SyncBatchNorm.backward`는 `torch.batch_norm_backward_reduce`로 로컬 `sum_dy` $$=\sum_j \partial L/\partial y_j$$와 `sum_dy_xmu` $$=\sum_j (\partial L/\partial y_j)(x_j-\mu)$$를 구한다. 둘을 이어 붙인 길이 $$2C$$ 텐서를 `all_reduce(SUM)`하고, `torch.batch_norm_backward_elemt`가 전체 합과 count로 로컬 입력 기울기를 계산한다. 여기서는 count가 forward에서 이미 모였으므로 합만 더하면 된다.

`grad_weight`·`grad_bias`는 이 함수에서 동기화하지 않는다. 소스 주석에는 "분산 학습이 all-reduce를 처리한다"고 적혀 있다. $$\gamma, \beta$$는 보통의 파라미터이므로 DDP의 기울기 all-reduce에 포함된다.

![SyncBatchNorm forward와 backward의 통신](/assets/img/posts/pytorch-syncbatchnorm/flow.webp)
_그림 1. SyncBatchNorm은 층마다 forward에서 길이 2C+1 텐서를 all_gather하고 backward에서 길이 2C 텐서를 all_reduce한다. 정규화와 기울기 계산 자체는 rank 로컬 텐서에서 한다. (출처: PyTorch 2.11 `torch/nn/modules/_functions.py`를 바탕으로 직접 작성)_

한 층이 보내는 데이터는 채널 수에 비례하는 수백~수천 개의 실수이고 활성화 텐서 크기와는 무관하다. 대신 BN 층마다 forward 1번, backward 1번의 집합 통신이 생기고, 각 통신은 동기적으로 끝날 때까지 기다린다(`async_op=False`). 비용은 데이터량보다 횟수와 지연에서 나온다. 6장에서 잰다.

## 3. SyncBN 통계가 전체 배치 BN과 같은지 확인한다

### 3.1 이 환경의 제약: Gloo CUDA all_reduce

이 환경은 Windows라 NCCL이 없고 Gloo만 쓸 수 있다. SyncBatchNorm은 입력이 GPU에 있어야 하므로 CUDA 텐서를 Gloo로 통신해야 한다. 연산별로 확인한 결과는 다음과 같다(`gloo_cuda_probe.py`).

```text
all_gather CUDA 텐서 OK: [1.0, 2.0]
broadcast  CUDA 텐서 OK: 1.0
torch.multiprocessing.spawn.ProcessExitedException: process 1 terminated with exit code 3221225477
```

all_gather와 broadcast는 동작하지만, CUDA 텐서 `all_reduce`는 프로세스가 접근 위반(0xC0000005)으로 죽는다. [NCCL·Gloo 디버깅 글]({% post_url 2025-06-02-distributed-nccl-gloo-debugging %})에서도 같은 현상을 다뤘다. SyncBN forward의 all_gather는 그대로 쓸 수 있지만, backward의 all_reduce와 DDP 기울기 all-reduce가 죽는다. 그래서 GPU에서 돌린 분산 실험(1장, 3.2절)에는 CUDA 텐서의 all_reduce만 CPU로 복사해 처리하는 우회를 넣었다. 이 우회는 결과 값에는 영향이 없지만 시간에는 영향을 주므로, 시간 측정(6장)은 우회 없는 CPU 경로로 따로 했다.

```python
# gloo_cuda_shim.py (요약)
_orig_all_reduce = dist.all_reduce

def _all_reduce_via_cpu(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
    if tensor.is_cuda:
        cpu = tensor.cpu()
        _orig_all_reduce(cpu, op=op, group=group, async_op=False)
        tensor.copy_(cpu)
        return None
    return _orig_all_reduce(tensor, op=op, group=group, async_op=async_op)

def install():
    dist.all_reduce = _all_reduce_via_cpu   # SyncBN backward가 부르는 함수를 교체

def ddp_cpu_allreduce_hook(state, bucket):  # DDP comm hook: 기울기 버킷을 CPU에서 평균
    buf = bucket.buffer()
    cpu = buf.cpu()
    _orig_all_reduce(cpu)
    buf.copy_(cpu.div_(dist.get_world_size()))
    fut = torch.futures.Future()
    fut.set_result(buf)
    return fut
```

SyncBN backward는 `torch.distributed.all_reduce`를 모듈 속성으로 찾아 부르므로 모듈 속성을 바꾸면 우회가 적용된다. DDP 기울기 동기화는 C++ Reducer가 하므로 공식 API인 `register_comm_hook`으로 바꿨다. 계산 결과는 같고 통신 경로에 GPU↔CPU 복사가 더해진다. NCCL 환경에서는 이 우회가 필요 없다.

### 3.2 같은 입력을 나눠서 비교한다

전체 배치 8개(채널 16, 8×8)를 만들고 프로세스 1개에서 `nn.BatchNorm2d`로 계산한 값을 기준으로 삼는다. 같은 배치를 rank 수만큼 나눠 각 rank에서 `nn.BatchNorm2d`와 `nn.SyncBatchNorm`으로 계산하고 결과를 이어 붙여 기준과 비교한다(`exp1_equivalence.py`, 프로세스 띄우기와 비교 출력 생략).

```python
def reference(sizes):
    # 프로세스 1개, 전체 배치로 계산한 기준값
    x, dy = make_global(sizes)
    x = x.cuda().requires_grad_()
    bn = nn.BatchNorm2d(C).cuda()
    y = bn(x)
    y.backward(dy.cuda())
    return y.detach().cpu(), x.grad.cpu(), bn.running_mean.cpu(), bn.running_var.cpu(), bn.weight.grad.cpu()

def worker(rank, world, init, sizes, q):
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    torch.cuda.set_device(0)
    gloo_cuda_shim.install()  # CUDA all_reduce를 CPU 경유로 (환경 제약)
    x, dy = make_global(sizes)
    start = sum(sizes[:rank]); end = start + sizes[rank]
    xs, dys = x[start:end].cuda(), dy[start:end].cuda()
    out = {}
    for kind in ["bn", "syncbn"]:
        layer = (nn.BatchNorm2d(C) if kind == "bn" else nn.SyncBatchNorm(C)).cuda()
        xi = xs.clone().requires_grad_()
        y = layer(xi)
        y.backward(dys)
        wg = layer.weight.grad.clone()
        dist.all_reduce(wg)  # DDP가 하는 기울기 합을 흉내 낸다
        out[kind] = (y.detach().cpu(), xi.grad.cpu(), layer.running_mean.cpu(),
                     layer.running_var.cpu(), wg.cpu())
    q.put((rank, out))
```

```text
== world_size=2, rank별 배치 [4, 4] (전체 8) ==
[bn    ] 출력 y 2.2e-01, 입력 기울기 1.1e-01, running_mean 2.6e-02, running_var 1.0e-01, weight 기울기(합) 6.7e+00
[syncbn] 출력 y 4.8e-07, 입력 기울기 2.4e-07, running_mean 1.5e-08, running_var 1.2e-07, weight 기울기(합) 7.6e-06
rank별 running_mean[:3] (bn): [[0.1329, 0.1381, 0.1637], [0.1403, 0.1186, 0.1433]]
rank별 running_mean[:3] (syncbn): [[0.1366, 0.1283, 0.1535], [0.1366, 0.1283, 0.1535]]
기준 running_mean[:3]: [0.1366, 0.1283, 0.1535]

== world_size=4, rank별 배치 [2, 2, 2, 2] (전체 8) ==
[bn    ] 출력 y 4.3e-01, 입력 기울기 2.2e-01, running_mean 6.7e-02, running_var 2.7e-01, weight 기울기(합) 7.5e+00
[syncbn] 출력 y 4.8e-07, 입력 기울기 2.4e-07, running_mean 1.5e-08, running_var 1.2e-07, weight 기울기(합) 7.6e-06
rank별 running_mean[:3] (bn): [[0.1385, 0.1413, 0.1705], [0.1273, 0.1349, 0.157], [0.0866, 0.1135, 0.132], [0.1941, 0.1237, 0.1546]]
rank별 running_mean[:3] (syncbn): [[0.1366, 0.1283, 0.1535], [0.1366, 0.1283, 0.1535], [0.1366, 0.1283, 0.1535], [0.1366, 0.1283, 0.1535]]
기준 running_mean[:3]: [0.1366, 0.1283, 0.1535]

== world_size=2, rank별 배치 [3, 5] (전체 8) ==
[bn    ] 출력 y 2.7e-01, 입력 기울기 1.3e-01, running_mean 2.8e-02, running_var 1.5e-01, weight 기울기(합) 2.8e+00
[syncbn] 출력 y 4.8e-07, 입력 기울기 2.4e-07, running_mean 3.0e-08, running_var 2.4e-07, weight 기울기(합) 1.1e-05
rank별 running_mean[:3] (bn): [[0.145, 0.1417, 0.1671], [0.1316, 0.1204, 0.1454]]
rank별 running_mean[:3] (syncbn): [[0.1366, 0.1283, 0.1535], [0.1366, 0.1283, 0.1535]]
기준 running_mean[:3]: [0.1366, 0.1283, 0.1535]
```

숫자는 기준과의 최대 절댓값 차이이다. SyncBN은 세 경우 모두 출력·입력 기울기·두 버퍼의 차이가 5e-7 이하이고, 원소 수백 개를 더한 weight 기울기 합도 1e-5 수준이다. float32 반올림 오차 범위에서 기준과 같다. rank별 배치가 3과 5로 다른 경우도 같은데, count로 가중하는 all_gather 설계 덕분이다.

일반 BN은 rank 수가 늘어 rank당 배치가 줄수록 출력 차이가 0.22에서 0.43으로 커진다. 정규화 출력의 표준편차가 1 근처이므로 작은 차이가 아니다. weight 기울기 차이도 배치를 똑같이 나눈 두 경우에 6.7~7.5로 크다. 일반 BN은 정규화 결과 $$\hat x$$ 자체가 다르므로 그 위에서 계산한 $$\partial L/\partial\gamma = \sum \partial L/\partial y \cdot \hat x$$도 다르다. DDP가 기울기를 평균해도 이 차이는 사라지지 않는다.

### 3.3 CPU Gloo에서 같은 알고리즘을 다시 구현해 확인한다

3.2절은 우회가 들어간 실행이다. 통계 동기화의 원리를 우회 없이 보이려고 CPU 텐서와 CPU Gloo로도 같은 확인을 했다. `nn.SyncBatchNorm`을 CPU에서 그대로 쓸 수는 없다. 모듈의 장치 검사(2.1절)를 피해 autograd Function을 직접 불러도, 첫 단계 `torch.batch_norm_stats`가 CUDA 전용 연산이라 `NotImplementedError: Could not run 'aten::batch_norm_stats' with arguments from the 'CPU' backend`로 멈춘다(`cpu_function_probe.py`). 그래서 2.2·2.3절의 단계를 순수 PyTorch 연산으로 다시 썼다(`cpu_syncbn.py`, 일부 생략).

```python
class CPUSyncBNFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, running_mean, running_var, eps, momentum):
        C = x.size(1); dims = [0] + list(range(2, x.dim()))
        # 1) 로컬 mean, invstd, count -> 길이 2C+1
        mean = x.mean(dims)
        var = x.var(dims, unbiased=False)
        invstd = (var + eps).rsqrt()
        count = torch.tensor([x.numel() // C], dtype=x.dtype)
        combined = torch.cat([mean, invstd, count])
        # 2) all_gather: world × (2C+1)
        lst = [torch.empty_like(combined) for _ in range(dist.get_world_size())]
        dist.all_gather(lst, combined)
        allc = torch.stack(lst)
        mean_all, invstd_all, count_all = allc[:, :C], allc[:, C:2 * C], allc[:, 2 * C:]
        # 3) count 가중으로 전체 mean, var (batch_norm_gather_stats_with_counts와 같은 식)
        n = count_all.sum()
        gmean = (count_all * mean_all).sum(0) / n
        var_all = invstd_all.pow(-2) - eps
        gvar = (count_all * (var_all + (mean_all - gmean) ** 2)).sum(0) / n
        ginvstd = (gvar + eps).rsqrt()
        with torch.no_grad():
            running_mean.mul_(1 - momentum).add_(momentum * gmean)
            running_var.mul_(1 - momentum).add_(momentum * gvar * n / (n - 1))
        ...  # 정규화와 ctx 저장

    @staticmethod
    def backward(ctx, dy):
        ...
        sum_dy = dy.sum(dims); sum_dy_xmu = (dy * xmu).sum(dims)
        grad_weight = sum_dy_xmu * ginvstd; grad_bias = sum_dy   # 로컬 값, DDP가 평균한다
        combined = torch.cat([sum_dy, sum_dy_xmu])
        dist.all_reduce(combined)                                 # all_reduce(SUM) 길이 2C
        sum_dy, sum_dy_xmu = combined[:C], combined[C:]
        g = (weight * ginvstd).view(shape)
        dx = g * (dy - (sum_dy / n).view(shape) - xmu * (ginvstd ** 2 * sum_dy_xmu / n).view(shape))
        return dx, grad_weight, grad_bias, None, None, None, None
```

3.2절과 같은 입력으로 CPU 프로세스 2·4개에서 비교했다. 마지막 줄은 rank별 배치가 3·5인 CPU 결과를 GPU에서 계산한 전체 배치 BN과 비교한 값이다(`exp5_cpu_equivalence.py`).

```text
CPU Gloo world=2 배치 [4, 4]: 출력 y 4.8e-07, 입력 기울기 1.8e-07, running_mean 1.5e-08, running_var 2.4e-07, weight 기울기(합) 1.1e-05
CPU Gloo world=4 배치 [2, 2, 2, 2]: 출력 y 4.8e-07, 입력 기울기 2.4e-07, running_mean 1.5e-08, running_var 1.2e-07, weight 기울기(합) 7.6e-06
CPU Gloo world=2 배치 [3, 5]: 출력 y 4.8e-07, 입력 기울기 1.8e-07, running_mean 1.5e-08, running_var 2.4e-07, weight 기울기(합) 1.1e-05
GPU 전체 배치 BN과 비교: 출력 y 4.8e-07, 입력 기울기 1.8e-07
```

차이는 3.2절의 GPU `nn.SyncBatchNorm`과 같은 수준이다. 길이 $$2C+1$$ 텐서 하나의 all_gather와 길이 $$2C$$ 텐서 하나의 all_reduce만으로 전체 배치 BN의 forward·backward가 재현된다. 2장에서 소스를 읽고 정리한 설명이 맞다는 것을 확인했다.

## 4. `convert_sync_batchnorm`으로 바꾸기

실전에서는 모델의 BN 층을 직접 고치지 않고 `SyncBatchNorm.convert_sync_batchnorm`을 쓴다. 소스는 모듈 트리를 재귀로 돌며 `_BatchNorm`의 하위 클래스(`BatchNorm1d`·`2d`·`3d`)를 `SyncBatchNorm`으로 바꾼다. 새 층은 `weight`·`bias` 파라미터 객체와 `running_mean`·`running_var`·`num_batches_tracked` 버퍼를 그대로 넘겨받는다(`convert_demo.py`).

```python
net = torchvision.models.resnet18(num_classes=10)
bn_before = net.bn1
w_before = net.bn1.weight
net.bn1.running_mean.fill_(0.5)
n_bn = sum(isinstance(m, nn.BatchNorm2d) for m in net.modules())

net = nn.SyncBatchNorm.convert_sync_batchnorm(net)
print("BatchNorm2d 수:", n_bn, "->", sum(isinstance(m, nn.BatchNorm2d) for m in net.modules()))
print("SyncBatchNorm 수:", sum(isinstance(m, nn.SyncBatchNorm) for m in net.modules()))
print("bn1 타입:", type(net.bn1).__name__, "| 새 객체인가:", net.bn1 is not bn_before)
print("weight 객체 공유:", net.bn1.weight is w_before)
print("running_mean 유지:", net.bn1.running_mean[:3].tolist())

# 분산 초기화 없이 학습 모드 forward: need_sync=False라 일반 F.batch_norm으로 동작한다
x = torch.randn(4, 3, 32, 32)
print("dist 미초기화 forward:", tuple(net(x).shape))
```

```text
BatchNorm2d 수: 20 -> 0
SyncBatchNorm 수: 20
bn1 타입: SyncBatchNorm | 새 객체인가: True
weight 객체 공유: True
running_mean 유지: [0.5, 0.5, 0.5]
dist 미초기화 forward: (4, 10)
```

층 객체는 새로 만들지만 파라미터는 같은 객체이다. 그래도 순서는 지켜야 한다. 변환을 먼저 하고 DDP로 감싼 다음 옵티마이저를 만든다. DDP는 감쌀 때 받은 모듈의 파라미터로 버킷과 hook을 준비한다. 공식 문서도 "DDP로 감싸기 전에" 변환하라고 안내한다. 분산이 초기화되지 않은 단일 프로세스에서는 일반 BN처럼 동작하므로 같은 코드로 단일 GPU 디버깅도 할 수 있다.

반대로 분산이 초기화된 상태에서 CPU 텐서로 학습 forward를 하면 2.1절의 장치 검사에 걸린다(`cpu_error.py`, Gloo CPU 2프로세스).

```text
ValueError: SyncBatchNorm expected input tensor to be on GPU or XPU or privateuseone
eval 모드 CPU forward: (2, 4, 8, 8)
```

평가 모드에서는 동기화 경로를 타지 않으므로 CPU에서도 동작한다. 학습 스크립트의 기본 형태는 다음과 같다.

```python
model = build_model()
model = nn.SyncBatchNorm.convert_sync_batchnorm(model)   # 1) 변환
model = model.to(local_rank)
model = DDP(model, device_ids=[local_rank])               # 2) DDP로 감싸기
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)   # 3) 옵티마이저
```

`process_group` 인자를 주면 동기화 범위를 그룹 안으로 좁힐 수 있다. 문서 예시는 rank 8개를 4개씩 두 그룹으로 나눈다. 노드 안의 GPU끼리만 통계를 모으면 노드 간 통신을 피하면서 통계에 쓰는 배치를 4배로 늘릴 수 있다. 이때 `new_group`은 그룹에 속하지 않는 rank도 포함해 모든 rank가 같은 순서로 불러야 한다.

## 5. GPU당 배치가 작을 때 정확도

### 5.1 실험 설계

GPU 1장으로 rank 16개를 띄워 학습할 수는 없다. 대신 3장의 결과를 이용해 단일 프로세스로 같은 계산을 재현한다. DDP + 일반 BN의 forward는 전체 배치를 rank 수만큼 조각내 조각마다 따로 정규화하는 것과 같다. 버퍼는 1장에서 본 대로 rank 0 조각의 통계로만 쌓인다. DDP가 기울기를 평균하는 것은 단일 프로세스에서 전체 배치의 평균 loss를 backward하는 것과 같다. SyncBN은 조각을 나누지 않은 전체 배치 BN과 같다(3장).

```python
class PerRankBN(nn.BatchNorm2d):
    """학습 때 배치를 per_rank 크기 조각으로 나눠 조각별로 정규화한다(DDP + 일반 BN 흉내)."""
    def __init__(self, c, per_rank):
        super().__init__(c); self.per_rank = per_rank
    def forward(self, x):
        if not self.training or self.per_rank >= x.size(0):
            return super().forward(x)
        chunks = x.split(self.per_rank)
        outs = [super(PerRankBN, self).forward(chunks[0])]  # rank 0: 버퍼 갱신
        for c in chunks[1:]:  # 다른 rank: 자기 통계로 정규화, 버퍼는 rank 0 것으로 덮어써진다
            outs.append(F.batch_norm(c, None, None, self.weight, self.bias, True, 0.0, self.eps))
        return torch.cat(outs)
```

조건은 다음과 같다(`exp3_accuracy.py`).

- 데이터: CIFAR-10 학습 50,000장, 테스트 10,000장. 좌우 반전과 4픽셀 패딩 랜덤 크롭.
- 모델: Conv-Norm-ReLU 5층(채널 32·32·64·64·128) + 전역 평균 풀링 + 선형층. 파라미터 141,034개.
- 학습: 전체 배치 32 고정, 3 epoch(4,686 step), SGD(momentum 0.9, Nesterov, weight decay 5e-4), OneCycle 최대 학습률 0.1. FP32.
- 비교: 일반 BN의 GPU당 배치 2·4·8(각각 GPU 16·8·4장에 해당), SyncBN(전체 32), GroupNorm(8그룹). 시드 2개씩.
- 평가: `model.eval()`로 running 버퍼를 써서 테스트 정확도를 잰다.

### 5.2 결과

`exp3_accuracy.py`를 설정마다 다른 실험과 겹치지 않게 실행했다. 학습 시간은 GPU당 배치 2가 약 70초, SyncBN이 15~21초였다. 배치 2가 오래 걸린 것은 조각마다 BN을 따로 부르는 시뮬레이션 때문이라 실제 DDP 시간과는 관계없다.

```text
{"kind": "bn", "per_rank": 2, "seed": 0, "acc": 69.84, "sec": 69.9}
{"kind": "bn", "per_rank": 2, "seed": 1, "acc": 68.24, "sec": 69.5}
{"kind": "bn", "per_rank": 4, "seed": 0, "acc": 74.75, "sec": 45.6}
{"kind": "bn", "per_rank": 8, "seed": 0, "acc": 76.48, "sec": 26.1}
{"kind": "bn", "per_rank": 4, "seed": 1, "acc": 75.42999999999999, "sec": 45.8}
{"kind": "bn", "per_rank": 8, "seed": 1, "acc": 77.82, "sec": 26.8}
{"kind": "bn", "per_rank": 32, "seed": 0, "acc": 78.52, "sec": 21.1}
{"kind": "bn", "per_rank": 32, "seed": 1, "acc": 77.8, "sec": 14.8}
{"kind": "gn", "per_rank": 32, "seed": 0, "acc": 70.67, "sec": 15.4}
{"kind": "gn", "per_rank": 32, "seed": 1, "acc": 69.85, "sec": 15.6}
```

| 정규화 | GPU당 배치 (흉내 낸 GPU 수) | 시드 0 (%) | 시드 1 (%) | 평균 (%) |
|---|---|---:|---:|---:|
| 일반 BN | 2 (16장) | 69.84 | 68.24 | 69.04 |
| 일반 BN | 4 (8장) | 74.75 | 75.43 | 75.09 |
| 일반 BN | 8 (4장) | 76.48 | 77.82 | 77.15 |
| SyncBN (전체 32) | 32와 같음 | 78.52 | 77.80 | **78.16** |
| GroupNorm (8그룹) | 무관 | 70.67 | 69.85 | 70.26 |

![GPU당 배치별 테스트 정확도](/assets/img/posts/pytorch-syncbatchnorm/acc.webp)
_그림 2. 전체 배치를 32로 고정하고 GPU당 배치만 바꿨다. 막대는 시드 2개의 평균, 점은 각 시드이다. (출처: 직접 작성)_

전체 배치와 학습 step 수, 학습률이 모두 같고 BN 통계를 내는 범위만 다르다. GPU당 배치가 2이면 정확도가 SyncBN보다 평균 9.1%p 낮다. 4에서는 3.1%p, 8에서는 1.0%p 차이로 줄어든다. 시드 사이 차이가 0.7~1.6%p이므로 배치 8과 SyncBN의 차이는 이 실험으로 가르기 어렵고, 2와 4의 하락은 시드 차이보다 확실히 크다.

손실이 큰 이유는 두 가지로 볼 수 있다. 하나는 학습 중 정규화 잡음이다. 이미지 2장의 평균·분산은 추정 오차가 커서 같은 이미지라도 짝이 된 이미지에 따라 정규화 결과가 달라진다. 다른 하나는 학습과 평가의 불일치이다. 학습 때는 2장짜리 통계로 정규화하고, 평가 때는 그 통계들의 이동 평균으로 정규화한다. 둘의 분포가 달라 글머리의 도입 장면처럼 평가 성능이 떨어진다. 이 실험에서는 두 요인을 따로 재지 않았다.

GroupNorm은 이 짧은 학습(3 epoch)에서 70.26%로 SyncBN보다 7.9%p 낮았다. GN 논문도 배치가 충분할 때는 BN이 조금 앞선다고 보고하지만, 이 차이는 그보다 크다. 학습률과 epoch을 BN에 맞춰 고른 영향이 섞여 있어 이 숫자를 GN의 일반적 성능으로 읽으면 안 된다. 이 실험에서 GN의 장점은 GPU당 배치와 상관없이 같은 결과를 낸다는 것뿐이다.

## 6. 통신 비용

SyncBN의 비용은 층마다 생기는 동기 집합 통신이다. 3.1절의 우회는 all_reduce마다 GPU↔CPU 복사를 더하므로 GPU에서 잰 시간은 싣지 않는다. 대신 우회가 필요 없는 CPU 경로로 쟀다. CPU 프로세스 2개에서 5장의 CNN을 DDP로 감싸고 BN을 3.3절의 `CPUSyncBNFn`으로 바꿔 학습 스텝 시간을 비교했다(`exp6_cpu_cost.py`). 다시 구현한 함수는 fused 연산이 아니라 계산 자체가 일반 BN보다 무겁다. 그래서 통신만 빼고 같은 계산을 하는 변형(`syncbn_nocomm`, 결과는 rank 로컬 BN과 같다)을 함께 재서 통신 비용을 분리했다. `dist.all_gather`·`dist.all_reduce`를 감싸 SyncBN이 부르는 횟수도 셌다. DDP 기울기 all-reduce는 C++ Reducer가 부르므로 이 횟수에 들어가지 않는다.

- 조건: 입력 32×32, rank당 배치 8과 32, FP32, 프로세스당 `torch.set_num_threads(4)`, 워밍업 5 step 후 50 step의 중앙값. rank 0의 값이다. 다른 실험과 겹치지 않게 실행했다.

```text
batch/rank=  8 bn            step   15.35 ms (sd 3.81), all_gather 0/step, all_reduce 0/step
batch/rank=  8 syncbn_nocomm step   21.75 ms (sd 7.44), all_gather 0/step, all_reduce 0/step
batch/rank=  8 syncbn        step   28.56 ms (sd 5.98), all_gather 5/step, all_reduce 5/step
batch/rank=  8 gn            step   13.61 ms (sd 2.77), all_gather 0/step, all_reduce 0/step
batch/rank= 32 bn            step   49.23 ms (sd 3.88), all_gather 0/step, all_reduce 0/step
batch/rank= 32 syncbn_nocomm step   76.16 ms (sd 7.32), all_gather 0/step, all_reduce 0/step
batch/rank= 32 syncbn        step   86.44 ms (sd 5.30), all_gather 5/step, all_reduce 5/step
batch/rank= 32 gn            step   46.70 ms (sd 4.65), all_gather 0/step, all_reduce 0/step
```

| rank당 배치 | 정규화 | 스텝 중앙값 (ms) | 표준편차 (ms) | all_gather/step | all_reduce/step |
|---:|---|---:|---:|---:|---:|
| 8 | BatchNorm2d | 15.35 | 3.81 | 0 | 0 |
| 8 | 재구현 SyncBN, 통신 제외 | 21.75 | 7.44 | 0 | 0 |
| 8 | 재구현 SyncBN | 28.56 | 5.98 | 5 | 5 |
| 8 | GroupNorm | **13.61** | 2.77 | 0 | 0 |
| 32 | BatchNorm2d | 49.23 | 3.88 | 0 | 0 |
| 32 | 재구현 SyncBN, 통신 제외 | 76.16 | 7.32 | 0 | 0 |
| 32 | 재구현 SyncBN | 86.44 | 5.30 | 5 | 5 |
| 32 | GroupNorm | **46.70** | 4.65 | 0 | 0 |

BN 층이 5개이므로 SyncBN은 스텝마다 all_gather 5번, all_reduce 5번을 한다. GPU의 `nn.SyncBatchNorm`도 같은 횟수였다(`exp4_cost.py`, 시간은 우회 때문에 싣지 않는다). 통신 제외 변형과의 차이가 통신 비용으로, 배치 8에서는 6.8 ms, 배치 32에서는 10.3 ms이다. 통신 10번이므로 한 번에 약 0.7~1.0 ms이다. 두 값의 차이 3.5 ms는 표준편차(5~7 ms)보다 작아 이 측정으로는 배치 크기의 영향을 가를 수 없다. 2장의 분석대로라면 보내는 양은 채널 수로 정해지고 활성화 크기와 무관하다. 재구현 함수의 계산 부담(배치 32에서 27 ms)은 fused CUDA 커널을 쓰는 `nn.SyncBatchNorm`에는 없는 비용이므로 SyncBN 자체의 비용으로 읽으면 안 된다.

이 숫자를 클러스터에 그대로 옮기면 안 된다. 이 환경에서는 CPU 프로세스 2개가 Gloo로 TCP 루프백 통신을 한다. [집합 통신 글]({% post_url 2025-05-21-distributed-collective-communication %})에서 본 것처럼 이 환경의 Gloo 지연은 클러스터 성능의 근거가 되지 못한다. 이 환경에서는 NVLink·InfiniBand 위 NCCL의 지연을 측정하지 못했다.

옮길 수 있는 것은 구조이다. SyncBN의 추가 비용은 (BN 층 수 × 2)번의 작은 동기 통신이고, 각 통신은 GPU 계산 흐름 중간에 끼어든다. 대표 모델의 BN 층 수는 다음과 같다(`count_bn.py`).

```text
resnet18   BN 층  20개, 채널 합   4800
resnet50   BN 층  53개, 채널 합  26560
resnet101  BN 층 104개, 채널 합  52672
```

ResNet-50이면 스텝마다 106번이다. 메시지는 작지만 횟수가 많아 지연이 쌓인다. forward 쪽에는 2.2절의 CPU-GPU 동기화도 층마다 들어간다. DDP의 기울기 all-reduce는 버킷 단위로 backward 계산과 겹치지만([DDP 동작 원리]({% post_url 2025-05-26-pytorch-ddp-internals %})), SyncBN의 통신은 다음 층 계산이 결과를 기다리므로 겹치지 않는다. GPU당 배치가 커서 BN 통계가 이미 안정적이면 이 비용을 낼 이유가 없다.

## 7. 대안: GroupNorm, LayerNorm, BN 동결

SyncBN 말고도 작은 GPU당 배치 문제를 피하는 방법이 있다.

| 방법 | 통계 범위 | 배치 크기 의존 | 통신 | 주 사용처 |
|---|---|---|---|---|
| SyncBatchNorm | 전체 rank의 배치 | 전체 배치에 의존 | 층마다 2번 | 검출·분할 처음부터 학습, 3D 의료 영상 |
| GroupNorm | 샘플 하나의 채널 그룹 | 없음 | 없음 | 검출·분할, 비디오 |
| LayerNorm | 샘플 하나의 모든 특징 | 없음 | 없음 | Transformer, ConvNeXt |
| BN 동결 (`FrozenBatchNorm2d`) | 사전학습 때 통계 고정 | 없음 | 없음 | 사전학습 백본 미세조정 |

GroupNorm(Wu & He, 2018)은 채널을 그룹으로 묶어 샘플 하나 안에서 통계를 낸다. 배치 차원을 쓰지 않으므로 GPU당 배치와 상관없고 학습·평가 동작이 같다. 논문은 ImageNet ResNet-50에서 GPU당 배치를 32에서 2로 줄일 때 BN의 오차는 크게 늘고 GN은 거의 그대로라고 보고한다. 대신 배치가 충분할 때는 BN보다 약간 낮다. 5장의 짧은 학습에서는 이 차이가 훨씬 크게 나왔다(7.9%p). 실무에서는 이미 BN으로 사전학습된 가중치를 GN 모델로 옮길 수 없다는 점이 걸림돌이다.

BN 동결은 사전학습 백본을 미세조정하는 검출 모델의 관행이다. torchvision의 `torchvision.ops.FrozenBatchNorm2d`는 `weight`·`bias`·`running_mean`·`running_var`를 모두 파라미터가 아닌 버퍼로 등록한다. 학습 모드에서도 배치 통계를 쓰지 않고 고정된 값으로 아핀 변환만 한다. `torchvision/models/detection/faster_rcnn.py`는 사전학습 가중치를 쓸 때 `norm_layer = misc_nn_ops.FrozenBatchNorm2d if is_trained else nn.BatchNorm2d`로 백본의 BN을 동결한다. 사전학습 통계가 대상 데이터에 맞는다는 가정이 있어야 한다.

SyncBN이 필요한 경우는 좁혀진다. BN이 들어간 구조를 처음부터 학습하거나 BN 통계까지 새 데이터에 맞춰야 하는데, 메모리 때문에 GPU당 배치를 키울 수 없을 때이다. MegDet(Peng et al., 2018)이 검출 학습에 GPU 간 BN을 도입한 것도 이 상황이다.

## 8. 함정과 체크리스트

- `convert_sync_batchnorm`은 DDP로 감싸기 전에 부른다. 옵티마이저도 변환 뒤에 만든다.
- `model.eval()`에서는 동기화하지 않는다. 평가는 running 버퍼를 쓰고, SyncBN이면 이 버퍼가 모든 rank에서 같다.
- 일반 BN + DDP의 평가 버퍼는 rank 0 데이터만 반영한다(`broadcast_buffers=True`). `broadcast_buffers=False`면 rank마다 버퍼가 달라 rank별 평가 결과가 다르다.
- SyncBN은 학습 forward에서 GPU 입력만 받는다. 분산이 초기화된 CPU 학습에서는 `ValueError`가 난다.
- 모든 rank가 같은 순서로 같은 BN 층을 지나야 한다. rank마다 다른 분기로 BN을 건너뛰면 all_gather 짝이 맞지 않아 멈춘다. 빈 배치는 처리되지만 forward 호출 자체는 해야 한다.
- forward에 CPU-GPU 동기화가 있어 CUDA Graph 캡처와 충돌할 수 있다(소스 주석, 이슈 #78549).
- 비용은 (BN 층 수 × 2)번의 작은 동기 통신이다. GPU당 배치가 16~32 이상이면 일반 BN으로 충분한지 먼저 잰다.
- 이 환경(Windows, Gloo)에서는 CUDA 텐서 all_reduce가 죽는다. SyncBN 실험에는 3.1절 같은 우회가 필요하고, 우회한 실행의 시간은 측정값으로 쓰지 않는다. `batch_norm_stats` 등 SyncBN의 fused 연산은 CUDA 전용이다.

## 9. 정리

DDP는 기울기를 평균하지만 BatchNorm 통계는 rank마다 따로 계산한다. GPU당 배치가 2~4이면 정규화가 그만큼 작은 배치에 맞춰지고, 평가 버퍼는 rank 0 데이터만 반영한다. SyncBatchNorm은 BN 층마다 forward에서 mean·invstd·count를 all_gather하고 backward에서 두 기울기 합을 all_reduce해 전체 배치 BN과 같은 결과를 낸다. 이 환경에서 rank 2·4개와 rank별 배치가 다른 경우 모두 float32 반올림 오차 범위에서 일치했고, 같은 알고리즘을 CPU Gloo에서 다시 구현해도 같았다. 비용은 층마다 생기는 작은 동기 통신이고, CPU Gloo 2프로세스에서는 BN 5층에 스텝당 7~10 ms였다. GroupNorm·LayerNorm·BN 동결은 통신 없이 같은 문제를 피한다.

다음 글은 [ZeRO Stage 1·2·3]({% post_url 2025-09-03-distributed-zero-stages %})이다. DDP가 rank마다 복제하는 옵티마이저 상태·기울기·파라미터를 나눠 갖는 방법을 다룬다.

## 참고 자료

- [PyTorch 문서: torch.nn.SyncBatchNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.SyncBatchNorm.html)
- [PyTorch 문서: DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)
- [PyTorch 문서: DDP Communication Hooks](https://docs.pytorch.org/docs/stable/ddp_comm_hooks.html)
- [PyTorch 소스: torch/nn/modules/_functions.py (SyncBatchNorm autograd Function)](https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/_functions.py)
- [PyTorch 소스: torch/nn/modules/batchnorm.py (SyncBatchNorm 모듈, convert_sync_batchnorm)](https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/batchnorm.py)
- [PyTorch 소스: torch/nn/parallel/distributed.py (broadcast_buffers, _sync_buffers)](https://github.com/pytorch/pytorch/blob/main/torch/nn/parallel/distributed.py)
- [PyTorch 이슈 #78549: SyncBatchNorm과 CUDA Graph 캡처](https://github.com/pytorch/pytorch/issues/78549)
- [torchvision 소스: torchvision/ops/misc.py (FrozenBatchNorm2d)](https://github.com/pytorch/vision/blob/main/torchvision/ops/misc.py)
- [Ioffe & Szegedy, Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift (2015)](https://arxiv.org/abs/1502.03167)
- [Wu & He, Group Normalization (2018)](https://arxiv.org/abs/1803.08494)
- [Peng et al., MegDet: A Large Mini-Batch Object Detector (2018)](https://arxiv.org/abs/1711.07240)
