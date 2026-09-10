---
title: "[Distributed] DeepSpeed, FSDP, Accelerate 비교: 무엇을 언제 쓰나"
date: 2025-12-11 19:42:00 +0900
last_modified_at: 2026-04-26 20:05:00 +0900
categories: [PyTorch, Distributed]
tags: [pytorch, distributed, deepspeed, fsdp, fsdp2, accelerate, zero, data-parallel]
description: "DeepSpeed, FSDP, Accelerate는 같은 층위의 도구가 아니다. Accelerate는 실행·설정 래퍼이고, FSDP는 PyTorch 내장 샤딩이며, DeepSpeed는 ZeRO·offload·자체 엔진을 가진 별도 라이브러리이다. 같은 학습 루프를 세 방식으로 바꾸고 Accelerate를 Gloo로 실제 실행해 백엔드가 어떻게 골라지는지 소스와 함께 확인한다."
---

> - **먼저 읽을 글**: [ZeRO Stage 1·2·3]({% post_url 2025-09-03-distributed-zero-stages %}), [FSDP와 FSDP2]({% post_url 2025-11-19-pytorch-fsdp2 %})
> - **다루는 API**: `accelerate.Accelerator`, `FullyShardedDataParallelPlugin`, `DeepSpeedPlugin`, `InitProcessGroupKwargs`, `accelerate launch`, `torch.distributed.fsdp.fully_shard`, `deepspeed.initialize`
{: .prompt-tip }

> 7B 모델을 GPU 8장으로 미세 조정하려고 예제를 찾으면 세 갈래가 나온다. 어떤 예제는 `deepspeed --num_gpus 8 train.py --deepspeed ds_config.json`으로 띄우고, 어떤 예제는 `fully_shard(block)`을 직접 부르며, 어떤 예제는 `accelerate launch train.py` 한 줄뿐이다. 셋 중 하나를 고르는 문제처럼 보이지만, Accelerate 설정 화면은 "FSDP를 쓸 것인가, DeepSpeed를 쓸 것인가"를 다시 묻는다. 이 글은 세 도구가 각각 무엇을 책임지는지부터 정리한다.

## 1. 세 도구의 층위

세 도구는 같은 층위에 있지 않다. 그림 1은 이 글에서 쓰는 층위 구분이다.

![DeepSpeed, FSDP, Accelerate의 층위](/assets/img/posts/distributed-deepspeed-fsdp-accelerate/layers.webp)
_그림 1. Accelerate는 학습 루프와 분산 백엔드 사이의 래퍼이고, DDP·FSDP는 PyTorch 안의 구현, DeepSpeed는 별도 엔진이다. 모두 아래의 torch.distributed 프로세스 그룹 위에서 돈다. (출처: 직접 작성)_

- **FSDP**(Fully Sharded Data Parallel)는 PyTorch에 들어 있는 샤딩 데이터 병렬이다. 파라미터·기울기·optimizer state를 rank 수만큼 나누고, 층 단위로 all-gather → 계산 → 해제를 반복한다. ZeRO Stage 3를 PyTorch 모듈 hook으로 구현한 것이다. PyTorch 2.11에는 `FlatParameter` 기반 FSDP1(`FullyShardedDataParallel` 래퍼)과 DTensor 기반 FSDP2(`fully_shard`)가 같이 있다. 동작은 [FSDP 글]({% post_url 2025-11-19-pytorch-fsdp2 %})에서 다뤘다.
- **DeepSpeed**는 Microsoft가 만든 별도 학습 라이브러리이다. `deepspeed.initialize()`가 모델을 엔진(`DeepSpeedEngine`)으로 감싸고, backward·step·기울기 누적·loss scaling·체크포인트를 엔진이 맡는다. ZeRO 1·2·3, CPU/NVMe offload(ZeRO-Offload, ZeRO-Infinity), 파이프라인 병렬, 자체 CUDA 커널(fused Adam 등)을 json 설정 하나로 켠다. ZeRO의 원리는 [ZeRO 글]({% post_url 2025-09-03-distributed-zero-stages %})에서 다뤘다.
- **Accelerate**는 Hugging Face의 실행·설정 래퍼이다. 직접 샤딩하지 않는다. `Accelerator.prepare()`가 설정에 따라 모델을 DDP, FSDP, DeepSpeed 엔진 중 하나로 바꾸고, `accelerator.backward()`가 그 백엔드에 맞는 backward를 부른다. `accelerate launch`는 내부에서 torchrun이나 deepspeed launcher를 부른다.

그래서 "DeepSpeed vs FSDP"는 같은 층의 대안 비교이고, "Accelerate vs 둘"은 비교가 아니라 조합이다. Accelerate + FSDP, Accelerate + DeepSpeed가 모두 흔한 구성이다.

## 2. 같은 학습 루프를 세 방식으로 바꾸기

### 2.1 기준 스크립트

비교에 쓴 모델은 64 → 256 → 256 → 256 → 10의 작은 MLP이다. 블록 3개(`Linear` + `GELU`)와 `head`로 되어 있다. 데이터는 고정 시드로 만든 512개 표본이고, 전역 배치 64로 8 step을 돈다. 분산이 없는 기준 실행부터 둔다.

```python
# baseline.py (common.py의 MLP, make_data 정의는 생략)
torch.manual_seed(0)
model = MLP()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
dl = DataLoader(make_data(), batch_size=64, shuffle=False)
for step, (x, y) in enumerate(dl):
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
    print(f"step {step} loss {loss.item():.6f}")
```

```text
step 0 loss 2.296761
step 1 loss 2.292315
step 2 loss 2.292381
step 3 loss 2.274976
step 4 loss 2.267939
step 5 loss 2.272686
step 6 loss 2.238235
step 7 loss 2.252298
```

아래 세 방식은 모두 이 루프를 바꾼 것이다. 프로세스 2개가 전역 배치 64를 32씩 나눠 받는다. 분산 실행의 loss는 두 rank의 loss를 평균한 값이다.

### 2.2 PyTorch만: DDP와 FSDP2

PyTorch만 쓰면 프로세스 그룹, 샘플러, 래핑을 코드에 직접 쓴다. 아래는 실행한 `native.py`를 줄인 것이다. `mode`에 따라 DDP 또는 FSDP2를 쓴다.

```python
# native.py (요약: import, mp.spawn, Windows libuv 우회 import는 생략)
def worker(rank, world, mode, port):
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(0)
    model = MLP()
    if mode == "ddp":
        model = DDP(model)
    else:
        mesh = init_device_mesh("cpu", (world,))
        for blk in model.blocks:          # 블록마다 한 단위로 샤딩
            fully_shard(blk, mesh=mesh)
        fully_shard(model, mesh=mesh)     # 나머지(head)는 루트 단위
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)  # FSDP2는 샤딩 뒤에 옵티마이저를 만든다
    ...  # rank마다 배치의 앞 32개 / 뒤 32개를 받는 DataLoader
    for step, (x, y) in enumerate(dl):
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        l = loss.detach().clone(); dist.all_reduce(l); l /= world
        if rank == 0:
            print(f"step {step} loss {l.item():.6f}")
```

```text
model type: DistributedDataParallel
step 0 loss 2.296762
step 1 loss 2.292315
step 2 loss 2.292381
step 3 loss 2.274976
step 4 loss 2.267939
step 5 loss 2.272686
step 6 loss 2.238235
step 7 loss 2.252298
```

```text
model type: FSDPMLP
step 0 loss 2.296762
step 1 loss 2.292315
step 2 loss 2.292381
step 3 loss 2.274976
step 4 loss 2.267939
step 5 loss 2.272686
step 6 loss 2.238235
step 7 loss 2.252298
```

두 실행 모두 step 0을 빼면 기준 실행과 소수점 여섯째 자리까지 같다. step 0의 마지막 자리가 1 다른 것은 배치를 둘로 나눠 평균하면서 부동소수점 합산 순서가 달라졌기 때문이다. FSDP2는 모델 클래스를 `FSDPMLP`로 바꾼다. 이 동작은 FSDP 글에서 다뤘다.

FSDP2에서 지킬 순서가 하나 있다. optimizer는 `fully_shard` 뒤에 만든다. 샤딩 뒤의 파라미터는 원래 `nn.Parameter`가 아니라 DTensor로 바뀌므로, 먼저 만든 optimizer는 옛 텐서를 가리킨다.

### 2.3 DeepSpeed: 엔진이 루프를 가져간다

DeepSpeed는 이 환경에서 설치하지 못했다(5.1절). 아래는 DeepSpeed 문서의 설정 키와 대조한 개념 코드이고 실행하지 않았다.

```python
# DeepSpeed 버전 (개념 코드, 이 환경에서 실행하지 않음)
import deepspeed

ds_config = {
    "train_micro_batch_size_per_gpu": 32,   # rank당 배치
    "gradient_accumulation_steps": 1,
    "optimizer": {"type": "AdamW", "params": {"lr": 1e-3}},
    "zero_optimization": {"stage": 3},
}
model = MLP()
engine, opt, dl, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(),
                                          training_data=make_data(), config=ds_config)
for x, y in dl:
    loss = F.cross_entropy(engine(x), y)
    engine.backward(loss)   # loss scaling, 기울기 reduce-scatter를 엔진이 한다
    engine.step()           # optimizer step, zero_grad, 누적 경계 판단도 엔진이 한다
```

```bash
deepspeed --num_gpus 2 train_ds.py
```

달라지는 곳은 세 군데이다.

- optimizer를 설정에 적으면 엔진이 만든다. ZeRO의 optimizer state 분할과 fused Adam이 이 경로를 쓴다. 직접 만든 optimizer를 넘길 수도 있다.
- `loss.backward()`와 `opt.step()`, `opt.zero_grad()`가 `engine.backward()`와 `engine.step()`으로 바뀐다. 기울기 누적도 엔진이 `gradient_accumulation_steps`로 센다.
- 배치 크기는 설정 파일이 정한다. DeepSpeed 설정 문서는 `train_batch_size`가 `train_micro_batch_size_per_gpu` × `gradient_accumulation_steps` × GPU 수와 같아야 한다고 적는다.

DeepSpeed 쪽 설정 키 예시(Stage 2·3, offload)는 [ZeRO 글의 6.1절]({% post_url 2025-09-03-distributed-zero-stages %})에 있다.

### 2.4 Accelerate: 루프는 그대로 두고 prepare()만 넣는다

Accelerate 버전은 `prepare()`와 `accelerator.backward()` 두 곳만 바뀐다. 프로세스 그룹 생성, 샘플러 교체, 모델 래핑은 `prepare()` 안에서 일어난다.

```python
# accel_ddp.py (요약: mp.spawn으로 2프로세스를 띄우고 RANK 등 환경 변수를 넣는 부분은 생략)
acc = Accelerator(cpu=True, **kw)   # kw: mode가 fsdp면 fsdp_plugin을 넣는다
if rank == 0:
    print(acc.state)
set_seed(0)
model = MLP()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
dl = DataLoader(make_data(), batch_size=32, shuffle=False)  # 프로세스당 32 → 전역 64
model, opt, dl = acc.prepare(model, opt, dl)
if rank == 0:
    print("model type:", type(model).__name__, "| dataloader type:", type(dl).__name__)
    print("optimizer type:", type(opt).__name__)
for step, (x, y) in enumerate(dl):
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad(); acc.backward(loss); opt.step()
    loss_all = acc.gather(loss.detach()).mean()  # 두 rank 평균 = 전역 배치 loss
    acc.print(f"step {step} loss {loss_all.item():.6f}")
```

```text
Distributed environment: DistributedType.MULTI_CPU  Backend: gloo
Num processes: 2
Process index: 0
Local process index: 0
Device: cpu:0

Mixed precision type: no

model type: DistributedDataParallel | dataloader type: DataLoaderShard
optimizer type: AcceleratedOptimizer
step 0 loss 2.296762
step 1 loss 2.292315
step 2 loss 2.292381
step 3 loss 2.274976
step 4 loss 2.267939
step 5 loss 2.272686
step 6 loss 2.238235
step 7 loss 2.252298
```

loss는 2.2절의 DDP와 같다. `prepare()`는 모델을 `DistributedDataParallel`로, DataLoader를 `DataLoaderShard`로, optimizer를 `AcceleratedOptimizer`로 바꿨다. 기준 실행과 같은 loss가 나온 것은 DataLoader 분할 방식 때문이다. `split_batches=False`(기본값)에서 `BatchSamplerShard`는 원래 DataLoader의 배치를 차례로 rank에 나눠 준다. 배치 크기 32의 배치 0·1이 rank 0·1로 가므로, 한 step에서 두 rank가 보는 표본은 기준 실행의 배치 하나(64개)와 같다.

세 코드의 차이를 표로 모으면 다음과 같다.

| 바뀌는 곳 | PyTorch DDP / FSDP2 | DeepSpeed | Accelerate |
|---|---|---|---|
| 프로세스 그룹 | `init_process_group` 직접 | `deepspeed.initialize`가 처리 | `Accelerator()`가 처리 |
| 모델 래핑 | `DDP(model)` / 블록마다 `fully_shard` | 엔진이 감싼다 | `prepare()`가 백엔드를 골라 감싼다 |
| optimizer 생성 시점 | FSDP2는 샤딩 뒤 | 설정 또는 `initialize` 인자 | `prepare()` 앞이어도 된다 |
| backward / step | `loss.backward()`, `opt.step()` | `engine.backward()`, `engine.step()` | `acc.backward()`, `opt.step()` |
| 데이터 분할 | `DistributedSampler` 직접 | `training_data`를 주면 엔진이 만든다 | `prepare(dl)`이 교체 |
| 실행 명령 | `torchrun` | `deepspeed` | `accelerate launch` |

## 3. Accelerate가 백엔드를 고르는 방법

### 3.1 CPU에서는 fsdp_plugin이 조용히 무시된다

같은 `accel_ddp.py`를 `fsdp` 모드로 돌렸다. `FullyShardedDataParallelPlugin(fsdp_version=2, reshard_after_forward=True)`을 `Accelerator`에 넘긴 것만 다르다.

```text
Distributed environment: DistributedType.MULTI_CPU  Backend: gloo
Num processes: 2
Process index: 0
Local process index: 0
Device: cpu:0

Mixed precision type: no

model type: DistributedDataParallel | dataloader type: DataLoaderShard
optimizer type: AcceleratedOptimizer
step 0 loss 2.296762
...
```

(이후 loss 8줄은 앞의 DDP 실행과 글자 하나까지 같아서 줄였다.)

플러그인을 넘겼는데 모델은 여전히 `DistributedDataParallel`이고 경고도 없다. 원인은 `accelerate/state.py`의 `AcceleratorState.__init__`에 있다. `DistributedType.FSDP`로 바꾸는 분기는 `distributed_type`이 `MULTI_GPU`, `MULTI_XPU` 같은 가속기 목록일 때만 들어간다.

```python
# accelerate/state.py (1.16.0) AcceleratorState.__init__ 발췌
elif os.environ.get("ACCELERATE_USE_DEEPSPEED", "false").lower() == "true" and not cpu:
    self.distributed_type = DistributedType.DEEPSPEED
    ...
elif self.distributed_type in [
    DistributedType.MULTI_GPU, DistributedType.MULTI_MLU, ...  # MULTI_CPU는 없다
]:
    ...
    if (os.environ.get("ACCELERATE_USE_FSDP", "false").lower() == "true" or fsdp_plugin is not None) or (...):
        self.distributed_type = DistributedType.FSDP
```

DeepSpeed 분기에도 `and not cpu`가 붙어 있다. 그림 2는 이 소스를 따라 그린 선택 순서이다.

![Accelerator가 distributed_type을 고르는 순서](/assets/img/posts/distributed-deepspeed-fsdp-accelerate/accelerate_dispatch.webp)
_그림 2. Accelerate 1.16의 `PartialState._prepare_backend`와 `AcceleratorState.__init__`를 따라 단순화한 선택 순서이다. CPU 분산(MULTI_CPU)에서는 DeepSpeed·FSDP 플러그인이 모두 적용되지 않는다. (출처: Accelerate 소스를 바탕으로 직접 작성)_

`Accelerator.__init__`도 같은 정보를 환경 변수로 남긴다. `fsdp_plugin`을 받으면 `os.environ["ACCELERATE_USE_FSDP"] = "true"`를, `deepspeed_plugin`을 받으면 `ACCELERATE_USE_DEEPSPEED`를 설정한다(`accelerate/accelerator.py`). `accelerate launch --use_fsdp`나 `accelerate config`의 yaml도 이 환경 변수를 worker에 넘긴다. 코드에 플러그인을 쓰는 방식과 설정 파일 방식이 같은 분기로 모인다.

이 동작 때문에 점검할 것이 하나 있다. Accelerate로 FSDP나 DeepSpeed를 쓴다고 믿을 때는 `print(accelerator.state)`의 `Distributed environment` 줄이 `FSDP`나 `DEEPSPEED`인지 확인한다. CPU에서 디버깅한 설정이 GPU 클러스터에서도 같은 백엔드로 돈다는 보장은 없다.

### 3.2 GPU에서 FSDP2로 prepare하기

FSDP 분기에 들어가려면 GPU가 필요하다. GPU에서 `Accelerator`는 백엔드로 NCCL을 고른다. Windows용 PyTorch에는 NCCL이 없어서 그대로는 프로세스 그룹을 만들지 못한다.

```text
  File "D:\pytorch-blog-lab\.venv\Lib\site-packages\torch\distributed\distributed_c10d.py", line 2099, in _new_process_group_helper
    raise RuntimeError("Distributed package doesn't have NCCL built in")
RuntimeError: Distributed package doesn't have NCCL built in
```

(앞의 traceback은 줄였다.)

`InitProcessGroupKwargs(backend="gloo")`를 `kwargs_handlers`로 넘기면 백엔드를 바꿀 수 있다. `PartialState`는 사용자가 준 `backend`를 `_prepare_backend`의 기본값보다 먼저 쓴다. 다만 Windows Gloo에서는 CUDA 텐서로 `all_reduce`·`reduce_scatter`를 부르면 프로세스가 죽는다([NCCL·Gloo 디버깅 글]({% post_url 2025-06-02-distributed-nccl-gloo-debugging %})). 프로세스 2개로 돌린 실행도 `exit code 3221225477`(0xC0000005)로 끝났다. 그래서 GPU 쪽은 프로세스 1개(world size 1)로 `prepare()`가 무엇을 만드는지만 확인했다.

```python
# accel_gpu.py (요약: 환경 변수 설정, Windows libuv 우회 import는 생략)
wrap = dict(auto_wrap_policy="transformer_based_wrap",
            transformer_cls_names_to_wrap=["Sequential"]) if "wrap" in sys.argv else {}
plugin = FullyShardedDataParallelPlugin(fsdp_version=2, reshard_after_forward=True, **wrap)
pg = InitProcessGroupKwargs(backend="gloo")  # Windows에는 NCCL이 없다
acc = Accelerator(fsdp_plugin=plugin, kwargs_handlers=[pg])
...
model = MLP()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)   # prepare 앞에서 만든다
model, opt, dl = acc.prepare(model, opt, dl)
w = model.blocks[0][0].weight
print("weight type:", type(w).__name__, "placements:", w.placements, "local:", tuple(w.to_local().shape))
print("FSDP units:", [n or "(root)" for n, m in model.named_modules() if isinstance(m, FSDPModule)])
```

`auto_wrap_policy`를 주지 않았을 때의 출력이다.

```text
Distributed environment: DistributedType.FSDP  Backend: gloo
Num processes: 1
Process index: 0
Local process index: 0
Device: cuda:0

Mixed precision type: no

model type: FSDPMLP
MRO: ['FSDPMLP', 'FSDPModule', 'MLP']
weight type: DTensor placements: (Shard(dim=0),) local: (256, 64)
FSDP units: ['(root)']
step 0 loss 2.296761
step 1 loss 2.292315
step 2 loss 2.292381
step 3 loss 2.274976
step 4 loss 2.267939
step 5 loss 2.272685
step 6 loss 2.238235
step 7 loss 2.252298
```

`transformer_cls_names_to_wrap=["Sequential"]`을 준 실행은 FSDP 단위 줄만 다르고 나머지 출력은 같았다.

```text
FSDP units: ['(root)', 'blocks.0', 'blocks.1', 'blocks.2']
```

세 가지를 확인할 수 있다.

- `prepare()`는 2.2절에서 직접 부른 것과 같은 `fully_shard`를 부른다. 모델 클래스가 `FSDPMLP`로 바뀌고 가중치가 `Shard(dim=0)` DTensor가 된다. world size가 1이라 로컬 조각이 전체(256, 64)와 같다.
- wrap policy가 없으면 모델 전체가 FSDP 단위 하나(root)이다. 이때는 forward 동안 모든 파라미터를 한 번에 all-gather하므로, ZeRO-3의 "층 단위로 모으고 버린다"는 메모리 이득이 사라진다. Accelerate의 `fsdp2_prepare_model`(`accelerate/utils/fsdp_utils.py`)은 `auto_wrap_policy_func`가 참인 모듈마다 `fully_shard`를 부르고, 마지막에 모델 자체를 root로 감싼다. 실제 모델에서는 `transformer_based_wrap`과 decoder layer 클래스 이름을 주거나, Transformers 모델의 `_no_split_modules`를 쓰게 한다.
- optimizer를 `prepare()` 앞에서 만들어도 된다. 2.2절의 PyTorch 코드에서는 순서를 지켜야 했지만 Accelerate는 샤딩 뒤에 `fsdp2_switch_optimizer_parameters`로 optimizer의 `param_groups`가 새 DTensor를 가리키게 바꾼다. 그래서 `accelerate/accelerator.py`는 FSDP2를 준비할 때 `prepare_model()`만 따로 부르면 "FSDP2 preparation should be done via `accelerate.prepare()`, as it requires a model and an optimizer."라는 오류를 낸다.

### 3.3 DeepSpeed 플러그인: 설치 여부를 생성자에서 확인한다

DeepSpeed가 없는 환경에서 `DeepSpeedPlugin`을 만들고 `Accelerator`에 넘겨 봤다.

```python
# ds_probe.py
from accelerate.utils import is_deepspeed_available, DeepSpeedPlugin
print("is_deepspeed_available:", is_deepspeed_available())
plugin = DeepSpeedPlugin(zero_stage=2, gradient_accumulation_steps=1)
print("plugin made:", plugin.zero_stage, plugin.deepspeed_config["zero_optimization"])
from accelerate import Accelerator
acc = Accelerator(deepspeed_plugin=plugin)
```

```text
is_deepspeed_available: None
plugin made: 2 {'stage': 2, 'offload_optimizer': {'device': 'none', 'nvme_path': None}, 'offload_param': {'device': 'none', 'nvme_path': None}, 'stage3_gather_16bit_weights_on_model_save': False}
Traceback (most recent call last):
...
  File "D:\pytorch-blog-lab\.venv\Lib\site-packages\accelerate\accelerator.py", line 364, in __init__
    raise ImportError("DeepSpeed is not installed => run `pip install deepspeed` or build it from source.")
ImportError: DeepSpeed is not installed => run `pip install deepspeed` or build it from source.
```

(traceback 중간은 줄였다.)

플러그인 객체는 DeepSpeed 없이도 만들어진다. 플러그인은 Accelerate의 인자를 DeepSpeed json 형태(`zero_optimization` 사전)로 바꿔 두는 데이터 클래스이다. 실제 엔진은 `prepare()`에서 `deepspeed.initialize()`를 불러 만든다. `is_deepspeed_available()`이 `False`가 아니라 `None`을 돌려준 것은 Accelerate 1.16의 `_is_package_available` 반환값이 그대로 나왔기 때문이다. 조건문에서는 거짓으로 동작한다.

### 3.4 accelerate launch와 CPU 프로세스 수

`accelerate launch`의 실행 결과도 하나 남긴다. 학습 스크립트에는 분산 설정이 없고 `Accelerator()`만 있다.

```bash
python -m accelerate.commands.launch --cpu --num_processes 2 --main_process_port 39631 launch_demo.py
```

```text
The following values were not passed to `accelerate launch` and had defaults used instead:
	`--num_machines` was set to a value of `1`
	`--mixed_precision` was set to a value of `'no'`
	`--dynamo_backend` was set to a value of `'no'`
	`--num_cpu_threads_per_process` was set to `4` to improve out-of-box performance when training on CPUs
To avoid this warning pass in values for each of the problematic parameters or run `accelerate config`.
Distributed environment: DistributedType.NO
Num processes: 1
Process index: 0
Local process index: 0
Device: cpu

Mixed precision type: no

step 0 loss 2.303629
...
step 15 loss 2.200846
```

(중간 loss 14줄은 줄였다.)

`--num_processes 2`를 줬는데 프로세스는 1개이고 16 step을 혼자 돌았다. `accelerate/commands/launch.py`의 `launch_command`는 `--multi_gpu`, `--use_fsdp`, `--use_deepspeed`가 있고 `--cpu`가 아닐 때만 torchrun 기반 `multi_gpu_launcher`를 부른다. 나머지는 `simple_launcher`로 가고, `simple_launcher`는 `--mpirun_hostfile`이 있을 때만 mpirun으로 여러 프로세스를 띄운다. CPU 다중 프로세스 경로는 MPI를 전제한다.

`--multi_gpu`로 torchrun 경로를 타고, worker 안에서만 `Accelerator(cpu=True)`로 CPU·Gloo를 쓰게 하면 2프로세스로 돈다. Windows에서는 launcher 프로세스에도 libuv 우회를 넣어야 한다([DP에서 DDP로 옮기기]({% post_url 2025-05-29-pytorch-dp-to-ddp-migration %})의 `winfix.py`). 그래서 `accelerate.commands.launch.main`을 부르기 전에 우회 모듈을 import하는 진입점을 따로 만들었다.

```python
# accel_launch_win.py
import sys
import winfix  # noqa: F401  launcher 쪽 TCPStore도 use_libuv=False로
from accelerate.commands.launch import main
sys.exit(main())
```

```bash
python accel_launch_win.py --multi_gpu --num_processes 2 --main_process_port 39633 launch_demo.py --cpu
```

```text
...
Distributed environment: DistributedType.MULTI_CPU  Backend: gloo
Num processes: 2
Process index: 0
Local process index: 0
Device: cpu:0

Mixed precision type: no

step 0 loss 2.296762
step 1 loss 2.292315
...
step 7 loss 2.252298
```

(앞의 torch elastic 경고 `module 'signal' has no attribute 'SIGHUP'`, `SIGQUIT`와 중간 loss는 줄였다. 경고는 Windows에 없는 신호 처리기를 등록하려다 난 것이고 실행에는 영향이 없었다.)

8 step의 loss가 2.4절의 `mp.spawn` 실행과 같다. `accelerate launch`가 부른 torchrun이 worker마다 `RANK`, `LOCAL_RANK`, `WORLD_SIZE` 같은 환경 변수를 넣고, `Accelerator()`는 그 값을 읽는다. 2.4절에서 `mp.spawn`으로 띄우고 환경 변수를 직접 넣었을 때 같은 결과가 나온 것도 이 구조 덕분이다.

## 4. 기능 비교

아래 표는 각 공식 문서와 설치된 소스에서 확인한 내용이다. "이 환경"이라고 적은 칸만 직접 실행한 결과이다. DeepSpeed 칸은 모두 문서 인용이다.

| 항목 | FSDP / FSDP2 (PyTorch 2.11) | DeepSpeed | Accelerate 1.16 |
|---|---|---|---|
| 정체 | PyTorch 내장 샤딩 데이터 병렬 | 별도 학습 엔진 | 실행·설정 래퍼 |
| ZeRO 대응 | `FULL_SHARD`=Stage 3, `SHARD_GRAD_OP`=Stage 2, `NO_SHARD`=DDP. FSDP2는 `reshard_after_forward` True/False | Stage 0·1·2·3 (`zero_optimization.stage`) | 고른 백엔드를 따른다 |
| offload | 파라미터 CPU offload, 전부 아니면 전무(`CPUOffloadPolicy`) | optimizer·파라미터를 따로, CPU 또는 NVMe(NVMe는 Stage 3) | 백엔드 옵션을 넘긴다 |
| 혼합 정밀도 | `MixedPrecisionPolicy`. 혼합 정밀도 없이 bf16 optimizer도 가능 | json `bf16`/`fp16`. master weight와 optimizer step은 fp32 | `mixed_precision` 하나로 백엔드에 전달 |
| 체크포인트 | DCP sharded state dict, full state dict | 엔진 `save_checkpoint` + `zero_to_fp32.py`로 병합 | `save_state()`, `accelerate merge-weights` |
| 파이프라인 병렬 | 없음(`torch.distributed.pipelining`과 조합) | `PipelineModule` 있음 | DeepSpeed 파이프라인은 지원하지 않는다고 문서가 밝힘 |
| 설정 방식 | Python 코드 인자 | json 파일 | yaml(`accelerate config`) 또는 코드 플러그인 |
| torch.compile | FSDP1은 `use_orig_params=True` 필요, FSDP2는 원래 파라미터를 DTensor로 유지 | 이 글에서 확인하지 않음 | 백엔드를 따른다 |
| 실행 명령 | `torchrun` | `deepspeed` | `accelerate launch` |
| Windows | Gloo만(이 환경: CPU 텐서로만 2프로세스 동작) | 학습·추론 다수 기능 지원, AIO·GDS 미지원, `build_win.bat`로 빌드 | 순수 Python(이 환경: CPU 2프로세스 동작) |

혼합 정밀도 칸은 차이가 크다. Accelerate의 "FSDP vs DeepSpeed" 개념 가이드는 bf16으로 불러온 모델을 기준으로 다음 차이를 표로 정리한다.

| 단계 | FSDP | DeepSpeed |
|---|---|---|
| 준비(샤딩) 시 파라미터 | `torch_dtype` 그대로 | `torch_dtype`을 무시하고 fp32로 만든다 |
| optimizer step | `torch_dtype`에서 (혼합 정밀도를 켜면 fp32로 올린다) | 항상 fp32 |
| 학습 계산 | `MixedPrecision` 설정을 따른다 | json의 혼합 정밀도 설정을 따른다 |

가이드는 GPU 수가 적을 때 DeepSpeed가 준비 단계에서 fp32로 올리면서 메모리 부담이 커질 수 있다고 적는다. FSDP는 두 방식(bf16 그대로, fp32로 올림)을 모두 쓸 수 있고, DeepSpeed는 한 방식만 쓴다. 같은 모델을 두 백엔드로 옮겼을 때 loss 곡선이나 메모리가 다르면 이 차이를 먼저 의심한다. 정밀도 자체는 [FP16·BF16·FP8 글]({% post_url 2026-01-19-fp16-bf16-fp8-precision %})에서 다룬다.

prefetch도 다르다. FSDP1은 `forward_prefetch`, `backward_prefetch`를 사용자가 고르고, 가이드는 이 옵션이 추가 메모리를 쓴다고 적는다. DeepSpeed는 필요할 때 자동으로 켜고 `stage3_param_persistence_threshold` 같은 설정으로 조절한다. FSDP2는 backward prefetch가 항상 켜져 있다([FSDP 글]({% post_url 2025-11-19-pytorch-fsdp2 %})의 이전 표).

성능은 직접 비교하지 않았다. GPU 1장과 Windows Gloo로는 FSDP와 DeepSpeed의 통신·커널 차이를 잴 수 없다. 이번에 읽은 Accelerate 개념 가이드에도 처리량 수치는 없다. DeepSpeed ZeRO 튜토리얼은 Stage 1로 V100 8장에서 1.5B 파라미터 GPT-2를, V100 32장에서 10B 모델을 학습하는 예를 든다. 이 수치는 같은 조건에서 FSDP와 비교한 것이 아니므로 우열의 근거로 쓰지 않는다.

## 5. 이 환경에서 확인하지 못한 것

### 5.1 DeepSpeed 설치

공용 환경에 DeepSpeed 0.20.3을 설치하려 했지만 실패했다. 기본 빌드 격리에서는 setup.py가 `Unable to pre-compile ops without torch installed.`로 멈췄다. 빌드 격리를 끄고 `DS_BUILD_OPS=0`을 주자 `CUDA_HOME does not exist, unable to compile CUDA op(s)`로 멈췄다. 이 컴퓨터에는 CUDA toolkit(nvcc)이 없고 PyTorch 휠의 CUDA 런타임만 있다. DeepSpeed README의 Windows 절은 관리자 콘솔에서 `build_win.bat`로 휠을 빌드하는 방법을 안내한다. 이 글에서는 그 빌드를 하지 않았다. 2.3절의 DeepSpeed 코드와 4장의 DeepSpeed 칸은 문서 인용이다.

DeepSpeed의 CUDA 확장(fused Adam, CPU Adam, 추론 커널)은 빌드 시점이나 처음 import할 때 JIT로 컴파일된다. 이 점은 운영할 때도 신경 써야 한다. 컨테이너 이미지에 CUDA toolkit과 컴파일러를 넣어야 하고, 첫 실행이 오래 걸릴 수 있다. FSDP는 PyTorch 휠만으로 돈다.

### 5.2 다중 GPU FSDP와 NCCL

FSDP와 DeepSpeed를 제대로 비교하려면 NCCL과 GPU 여러 장이 필요하다. 이 환경에서는 GPU 경로를 world size 1로만 확인했고, 2프로세스 FSDP는 CPU 텐서로만 돌렸다. 메모리 측정은 FSDP 글의 5장(GPU 1장에 프로세스 2개, reduce-scatter만 CPU 경유)에 있다.

## 6. 선택 가이드

아래는 공식 문서의 기능 차이에서 끌어낸 글쓴이의 판단이다.

- 모델이 GPU 1장에 들어가고 GPU가 여러 장이면 DDP로 충분하다. 이때 Accelerate를 쓰면 코드를 바꾸지 않고 GPU 1장, CPU, 여러 장을 오갈 수 있다. 샤딩은 필요 없다.
- 모델·optimizer state가 GPU 1장에 안 들어가고 GPU 메모리 합으로는 들어가면 FSDP나 ZeRO-3가 필요하다. PyTorch만으로 끝내고 싶거나 torch.compile, DTensor 기반 TP와 조합(2D 병렬)하려면 FSDP2가 자연스럽다. TP와 묶는 방법은 [Tensor·Pipeline Parallel 글]({% post_url 2025-10-05-distributed-tensor-pipeline-parallel %})의 device mesh 절에 있다.
- GPU 메모리 합으로도 모자라서 optimizer state를 CPU로, 파라미터를 NVMe로 따로 내려야 하면 DeepSpeed 쪽에 선택지가 더 많다. FSDP의 offload는 파라미터 단위 전부 아니면 전무이다. 단, offload는 PCIe 대역폭과 바꾸는 거래이다([ZeRO 글]({% post_url 2025-09-03-distributed-zero-stages %})의 5장).
- 팀의 학습 코드가 Hugging Face Transformers의 `Trainer`나 TRL 위에 있으면 Accelerate를 거쳐 FSDP·DeepSpeed를 설정 파일로 바꿔 끼우는 편이 유지 비용이 적게 든다. 이미 공개된 DeepSpeed json 레시피를 그대로 재현해야 하면 DeepSpeed를, PyTorch 버전과 함께 움직이는 단일 의존성을 원하면 FSDP를 고른다.
- 파이프라인 병렬까지 필요하면 Accelerate의 DeepSpeed 경로로는 안 된다. Accelerate 문서는 DeepSpeed 파이프라인 병렬을 지원하지 않는다고 밝힌다. DeepSpeed를 직접 쓰거나 `torch.distributed.pipelining`, Megatron 계열 프레임워크를 쓴다.

## 7. 함정과 체크리스트

- [ ] `print(accelerator.state)`로 `Distributed environment`가 의도한 값(`FSDP`, `DEEPSPEED`)인지 확인한다. CPU에서는 FSDP·DeepSpeed 플러그인이 경고 없이 DDP로 바뀐다(3.1절).
- [ ] Accelerate FSDP2에는 `auto_wrap_policy`를 준다. 없으면 모델 전체가 FSDP 단위 하나가 되어 층 단위 샤딩의 메모리 이득이 없다(3.2절).
- [ ] PyTorch FSDP2를 직접 쓸 때는 `fully_shard` 뒤에 optimizer를 만든다. Accelerate는 `prepare()`에 모델과 optimizer를 함께 넘겨야 바꿔 끼워 준다.
- [ ] DeepSpeed json의 배치·누적 값과 코드의 DataLoader 배치 크기가 맞는지 확인한다. `train_batch_size` = micro batch × 누적 × GPU 수이다.
- [ ] FSDP와 DeepSpeed 사이를 옮기면 혼합 정밀도 기본 동작(bf16 로드 모델의 fp32 승격 여부)이 달라진다(4장).
- [ ] ZeRO-3/FSDP 체크포인트는 rank별 조각이다. 한 파일로 모으려면 FSDP는 full state dict나 `accelerate merge-weights`, DeepSpeed는 `zero_to_fp32.py`를 쓴다. rank 수를 바꿔 복원하는 문제는 [분산 체크포인트 글]({% post_url 2026-01-09-pytorch-distributed-checkpoint %})에서 다룬다.
- [ ] CPU 다중 프로세스를 `accelerate launch --cpu --num_processes N`으로 띄우면 MPI가 없을 때 1프로세스로 돈다(3.4절).
- [ ] Windows에서는 NCCL이 없다. `InitProcessGroupKwargs(backend="gloo")`로 프로세스 그룹은 만들 수 있지만, CUDA 텐서의 reduce 계열 집합 통신은 Gloo에서 죽는다.

## 8. 정리

FSDP는 PyTorch 안의 ZeRO-3 구현이고, DeepSpeed는 ZeRO 전 단계와 offload, 엔진, 커널을 함께 가진 별도 라이브러리이다. Accelerate는 둘 중 하나(또는 DDP)를 골라 같은 학습 루프에 끼워 주는 래퍼이다. 같은 MLP 학습을 PyTorch DDP, FSDP2, Accelerate로 바꿔 돌린 결과 loss는 소수점 여섯째 자리까지 같았다. Accelerate의 백엔드 선택은 `state.py`의 분기에서 정해지고, CPU에서는 FSDP·DeepSpeed 플러그인이 적용되지 않았다. 여러 노드에서 이 도구들을 띄울 때 필요한 환경 변수와 rendezvous는 [멀티노드 학습 환경 구성]({% post_url 2026-01-05-distributed-multinode-setup %})에서 다룬다.

## 참고 자료

- Hugging Face Accelerate, "FSDP vs DeepSpeed": <https://huggingface.co/docs/accelerate/concept_guides/fsdp_and_deepspeed>
- Hugging Face Accelerate, "Fully Sharded Data Parallel": <https://huggingface.co/docs/accelerate/usage_guides/fsdp>
- Hugging Face Accelerate, "DeepSpeed": <https://huggingface.co/docs/accelerate/usage_guides/deepspeed>
- Accelerate 소스: `src/accelerate/state.py`(`PartialState._prepare_backend`, `AcceleratorState.__init__`), `src/accelerate/accelerator.py`, `src/accelerate/utils/fsdp_utils.py`(`fsdp2_prepare_model`), `src/accelerate/commands/launch.py`(`launch_command`): <https://github.com/huggingface/accelerate/tree/main/src/accelerate>
- DeepSpeed, "Zero Redundancy Optimizer" 튜토리얼: <https://www.deepspeed.ai/tutorials/zero/>
- DeepSpeed, 설정 json 문서: <https://www.deepspeed.ai/docs/config-json/>
- DeepSpeed GitHub README(Windows 절): <https://github.com/deepspeedai/DeepSpeed>
- PyTorch 소스: `torch/distributed/fsdp/_fully_shard/_fully_shard.py`(`fully_shard`): <https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fully_shard.py>
- PyTorch 튜토리얼, "Getting Started with Fully Sharded Data Parallel (FSDP2)": <https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html>
