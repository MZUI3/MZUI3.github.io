---
title: "[Distributed] 분산 체크포인트(torch.distributed.checkpoint): rank 수가 바뀌어도 복원하기"
date: 2026-01-09 22:03:00 +0900
last_modified_at: 2026-04-26 20:05:00 +0900
categories: [PyTorch, Distributed]
tags: [pytorch, distributed, checkpoint, dcp, fsdp2, dtensor, resharding, gloo]
math: true
description: "rank마다 자기 shard를 저장하는 torch.distributed.checkpoint(DCP)의 저장 계획·.metadata·resharding 구조를 소스로 따라간다. Gloo 4프로세스로 FSDP2 모델을 저장한 뒤 2프로세스·1프로세스에서 다시 불러와 파라미터와 optimizer 상태가 같은지 확인하고, rank 0 수집 저장·dcp.save·async_save의 시간과 메모리를 잰다."
---

> - **먼저 읽을 글**: [FSDP와 FSDP2(fully_shard)]({% post_url 2025-11-19-pytorch-fsdp2 %}), [ZeRO Stage 1·2·3 원리]({% post_url 2025-09-03-distributed-zero-stages %})
> - **다루는 API**: `torch.distributed.checkpoint.save`·`load`·`async_save`, `get_state_dict`·`set_state_dict`, `StateDictOptions`, `FileSystemReader`, `DefaultLoadPlanner`, `dcp_to_torch_save`
{: .prompt-tip }

> GPU 4장으로 FSDP 학습을 돌리다가 장비 예약이 끝났다. 이어서 학습할 수 있는 장비는 GPU 2장짜리이고 평가는 GPU 1장에서 해야 한다. 그런데 rank마다 `model.state_dict()`를 저장해 두었더니 rank 0 파일에는 임베딩 행렬의 앞쪽 4분의 1만 들어 있다. rank 0에 전부 모아 `torch.save` 하자니 모델이 커질수록 rank 0 메모리가 먼저 터진다. 저장할 때와 불러올 때의 rank 수가 다르면 무엇을 어떻게 저장해야 하는지가 이 글의 질문이다.

## 1. 문제: rank 0에 모아 저장하는 방식의 한계

[FSDP2 글]({% post_url 2025-11-19-pytorch-fsdp2 %})에서 본 것처럼 `fully_shard`를 적용한 모델의 파라미터는 `DTensor`이고, 각 rank는 dim 0 기준 조각(shard)만 가진다. 실험에 쓴 모델은 임베딩 1001행, 너비 256, MLP 블록 4개짜리 작은 언어 모델(`TinyLM`, 파라미터 2,617,833개)이다. 1001행을 일부러 홀수로 두어 shard 크기가 고르지 않게 했다. world size 4로 AdamW 5 step을 학습하고 임베딩 가중치를 찍었다.

```python
# save_ws4.py 일부 (common.py: TinyLM, build(), train_step(), batch_for())
rank, ws = init_dist()                      # Gloo, CPU
m, opt = build()                            # 블록마다 fully_shard, 마지막에 루트도 fully_shard
for s in range(5):
    loss = train_step(m, opt, s, rank, ws)
    if rank == 0: print(f"step {s} loss {loss:.4f}")

msd, osd = get_state_dict(m, opt)           # DTensor shard 그대로
w = msd["emb.weight"]
print(f"[rank {rank}] emb.weight type={type(w).__name__} global={tuple(w.shape)} "
      f"local={tuple(w.to_local().shape)} placements={w.placements}")
```

```text
step 0 loss 7.1543
step 1 loss 7.0832
step 2 loss 7.0975
step 3 loss 7.1108
step 4 loss 7.1220
[rank 2] emb.weight type=DTensor global=(1001, 256) local=(251, 256) placements=(Shard(dim=0),)
[rank 0] emb.weight type=DTensor global=(1001, 256) local=(251, 256) placements=(Shard(dim=0),)
[rank 3] emb.weight type=DTensor global=(1001, 256) local=(248, 256) placements=(Shard(dim=0),)
[rank 1] emb.weight type=DTensor global=(1001, 256) local=(251, 256) placements=(Shard(dim=0),)
```

shard 크기는 `torch.chunk`와 같은 규칙을 따른다. 앞 rank가 $$\lceil 1001/4 \rceil = 251$$행씩 가져가고 마지막 rank가 남은 248행을 가진다. 이 상태로 rank마다 `torch.save(model.state_dict(), f"rank{rank}.pt")`를 하면 파일 4개가 생긴다. 파일 안의 조각 경계는 world size 4에 맞춰져 있다. world size 2에서는 경계가 501·500행으로 바뀌므로 파일을 그대로 대응시킬 수 없다.

흔한 대안은 전체 상태를 rank 0에 모으는 것이다. `StateDictOptions(full_state_dict=True, cpu_offload=True)`로 `get_state_dict`를 부르면 모든 shard를 all-gather 해서 rank 0만 전체 텐서를 받는다(`torch/distributed/checkpoint/state_dict.py`의 `StateDictOptions` 설명: `cpu_offload`와 `full_state_dict`가 같이 켜지면 rank 0만 state_dict를 받고 나머지는 빈 dict를 받는다). 그 dict를 rank 0이 `torch.save` 한다. 이 방식에는 두 가지 비용이 든다.

- **메모리**: rank 0이 모델 전체와 optimizer 상태 전체를 CPU 메모리에 한꺼번에 올린다. 파라미터 수가 $$P$$이고 fp32 AdamW라면 rank 0이 추가로 $$3 \times 4P$$ 바이트를 쓴다. 70B 모델이면 약 840 GB이다.
- **시간**: 쓰기는 rank 0 혼자 한다. 나머지 rank는 기다린다. 저장 장치의 병렬 쓰기 대역폭을 쓰지 못한다.

6장에서 8,395만 파라미터 모델로 재 보면 rank 0의 메모리만 888 MiB 늘어나고 저장 시간은 rank별 저장의 2.4배이다.

## 2. DCP의 구조: rank마다 자기 shard + 전역 metadata

`torch.distributed.checkpoint`(이하 DCP)는 각 rank가 자기 shard만 쓰고, 전체 텐서에서 각 조각이 어디에 놓이는지를 `.metadata` 파일 하나에 적는다. 불러올 때는 지금의 shard 배치를 보고 필요한 구간만 골라 읽는다. 이 과정이 resharding이다.

### 2.1 저장 프로토콜

`dcp.save`의 본체는 `state_dict_saver.py`의 `_save_state_dict`이다. 단계는 넷이다.

1. **local plan**: 각 rank가 `planner.create_local_plan()`으로 자기가 쓸 항목(`WriteItem`) 목록을 만든다. DTensor라면 항목마다 전체 크기, 이 rank 조각의 offset·size(`ChunkStorageMetadata`)가 들어간다(`planner_helpers.py`의 `_create_write_items_for_dtensor`).
2. **global plan**: coordinator(rank 0)가 모든 local plan을 모아 `create_global_plan()`을 부른다. 기본 planner는 여기서 여러 rank에 똑같이 있는 항목을 한 rank에만 남기고(`_dedup_save_plans.py`), 텐서마다 chunk 목록을 이어 붙여 `Metadata`를 만든다(`default_planner.py`의 `create_default_global_save_plan`). 1단계와 2단계는 `_DistWrapper.reduce_scatter`가 묶는다. local plan을 `gather_object`로 rank 0에 모으고, 고친 plan을 `scatter_object`로 돌려준다.
3. **write**: 각 rank가 받은 plan대로 `__{rank}_{n}.distcp` 파일에 텐서를 쓴다(`filesystem.py`, `DEFAULT_SUFFIX = ".distcp"`). 기본 직렬화 형식은 `SerializationFormat.TORCH_SAVE`이고, `_write_item`이 텐서 항목마다 `torch.save`를 부른다.
4. **finish**: 쓰기 결과(어느 파일 몇 바이트 위치에 있는지)를 rank 0에 모으고, rank 0이 `.metadata`를 쓴다. 이 단계는 `_DistWrapper.all_reduce`가 묶는다.

![DCP 저장 프로토콜](/assets/img/posts/pytorch-distributed-checkpoint/dcp_flow.webp)
_그림 1. dcp.save의 네 단계. 계획은 rank 0이 모아 고치고, 데이터는 rank마다 따로 쓰며, 마지막에 rank 0이 .metadata를 쓴다. (출처: PyTorch 소스를 바탕으로 직접 작성)_

데이터는 rank 0을 거치지 않는다. rank 0에 모이는 것은 계획과 쓰기 결과 같은 작은 Python 객체뿐이다.

### 2.2 불러오기와 resharding

`dcp.load(state_dict, checkpoint_id=...)`는 반환값이 없고, 인자로 받은 `state_dict` 안의 텐서를 제자리(in-place)에서 채운다. 그래서 먼저 지금의 배치에 맞는 빈 틀이 필요하다. 지금 world size 2로 `fully_shard`를 적용한 모델이라면 틀 안의 `emb.weight`는 501행 또는 500행짜리 DTensor이다.

`state_dict_loader.py`의 `_load_state_dict`도 같은 꼴이다. 각 rank가 `.metadata`를 읽고 local load plan을 만든다. `create_default_local_load_plan`은 틀의 텐서마다 저장된 chunk 목록과 지금 rank의 chunk가 겹치는 구간을 계산한다. 겹치는 구간마다 `ReadItem`이 하나 생긴다(`planner_helpers.py`의 `create_read_items_for_chunk_list`). 함수 설명에도 "resharding 알고리즘을 적용해 필요한 읽기를 계산한다"고 적혀 있다. 이 계산은 텐서 크기가 아니라 offset과 길이만 다루므로 저장할 때의 rank 수와 무관하게 동작한다. 조건이 하나 있다. 전체 크기(`md.size`)는 같아야 한다. 다르면 `Size mismatch between saved ... and current` 오류가 난다.

## 3. 저장 폴더와 .metadata 들여다보기

world size 4로 저장한 뒤의 폴더를 분산 초기화 없이 `FileSystemReader`로 읽었다.

```python
# inspect_meta.py
import os
from torch.distributed.checkpoint import FileSystemReader
p = "ckpt/step5"
for f in sorted(os.listdir(p)):
    print(f"{f:16s} {os.path.getsize(os.path.join(p, f)):>10,d} B")
md = FileSystemReader(p).read_metadata()
keys = list(md.state_dict_metadata)
print("항목 수:", len(keys))
print("앞 5개:", keys[:5])
print("optim 예:", [k for k in keys if k.startswith("optim.state.emb")])
t = md.state_dict_metadata["model.emb.weight"]
print("model.emb.weight:", type(t).__name__, "size", tuple(t.size), t.properties.dtype)
for i, c in enumerate(t.chunks):
    print(f"  chunk {i}: offsets={tuple(c.offsets)} sizes={tuple(c.sizes)}")
print("step:", type(md.state_dict_metadata["step"]).__name__)
for idx, info in md.storage_data.items():   # 어떤 chunk가 어느 파일 몇 바이트에 있는지
    if idx.fqn == "model.emb.weight":
        print(f"  {idx.fqn}[{idx.index}] offset={tuple(idx.offset)} -> "
              f"{info.relative_path} @ {info.offset:,d} (+{info.length:,d} B)")
```

```text
.metadata            73,031 B
__0_0.distcp      7,985,721 B
__1_0.distcp      8,006,219 B
__2_0.distcp      8,004,958 B
__3_0.distcp      7,987,166 B
항목 수: 121
앞 5개: ['model.emb.weight', 'model.blocks.0.norm.weight', 'model.blocks.0.norm.bias', 'model.blocks.0.fc1.weight', 'model.blocks.0.fc1.bias']
optim 예: ['optim.state.emb.weight.exp_avg', 'optim.state.emb.weight.exp_avg_sq', 'optim.state.emb.weight.step']
model.emb.weight: TensorStorageMetadata size (1001, 256) torch.float32
  chunk 0: offsets=(0, 0) sizes=(251, 256)
  chunk 1: offsets=(251, 0) sizes=(251, 256)
  chunk 2: offsets=(502, 0) sizes=(251, 256)
  chunk 3: offsets=(753, 0) sizes=(248, 256)
step: BytesStorageMetadata
  model.emb.weight[0] offset=(0, 0) -> __0_0.distcp @ 104,811 (+258,601 B)
  model.emb.weight[1] offset=(251, 0) -> __1_0.distcp @ 125,309 (+258,601 B)
  model.emb.weight[2] offset=(502, 0) -> __2_0.distcp @ 124,048 (+258,601 B)
  model.emb.weight[3] offset=(753, 0) -> __3_0.distcp @ 124,688 (+255,529 B)
```

출력에서 다섯 가지를 읽을 수 있다.

- 파일 이름 `__{rank}_{n}.distcp`의 첫 숫자는 쓴 rank이다. 각 rank가 약 8 MB씩 썼다. `.metadata`는 73 KB이다.
- 키는 중첩 dict를 점으로 펼친 FQN이다. `{"model": ..., "optim": ..., "step": 5}`로 저장했으므로 `model.`, `optim.` 접두사가 붙었다. optimizer 상태도 파라미터 번호가 아니라 `optim.state.emb.weight.exp_avg`처럼 파라미터 이름으로 저장된다. `get_state_dict`가 이렇게 바꿔 준다(4장).
- 텐서는 `TensorStorageMetadata`이다. 전체 크기 하나와 chunk 4개의 offset·size가 있다. 저장할 때의 shard 경계가 그대로 남는다.
- 정수 `5`처럼 텐서가 아닌 값은 `BytesStorageMetadata`로 저장된다. `torch.save`로 직렬화한 바이트이다. 모든 rank가 같은 키를 내놓지만 중복 제거(2.1절)로 한 rank만 쓴다.
- chunk 0은 251×256×4 = 257,024 바이트인데 파일에서는 258,601 바이트를 차지한다. 텐서마다 `torch.save` 머리 정보가 붙기 때문이다(2.1절의 `TORCH_SAVE` 형식).

## 4. get_state_dict와 set_state_dict

DCP의 `save`·`load`는 dict 안의 텐서를 저장하고 채우는 일만 한다. 모델과 optimizer에서 그 dict를 만들고 다시 넣는 일은 `torch.distributed.checkpoint.state_dict` 모듈이 맡는다. `model.state_dict()`·`optim.state_dict()`를 바로 쓰지 않는 이유는 셋이다.

1. **FQN 통일**: `optim.state_dict()["state"]`의 키는 파라미터 순번(0, 1, 2, …)이다. 순번은 optimizer를 만들 때의 파라미터 순서를 따르므로 구성이 달라지면 대응이 깨질 수 있다. `get_optimizer_state_dict`는 키를 `emb.weight` 같은 FQN으로 바꾼다. DDP의 `module.` 접두사, FSDP·activation checkpointing 래퍼가 끼우는 접두사도 지운다(`_get_fqns`).
2. **빈 optimizer 상태 초기화**: 막 만든 AdamW에는 `step`·`exp_avg`·`exp_avg_sq`가 아직 없다. `get_optimizer_state_dict`는 상태가 없으면 모든 파라미터에 0 기울기를 넣고 lr을 잠시 0으로 둔 채 `step()`을 한 번 불러 틀을 만든다(`_init_optim_state`). 이 틀이 있어야 `dcp.load`가 채울 자리가 생긴다(9장 함정 1).
3. **병렬화 방식을 가린다**: FSDP1·FSDP2·DDP·단일 프로세스 모델 모두 같은 함수로 다룬다. `StateDictOptions`로 전체 텐서 수집(`full_state_dict`), CPU로 내리기(`cpu_offload`), rank 0의 전체 상태를 받아 나눠 주기(`broadcast_from_rank0`)를 고른다.

저장과 불러오기는 다음처럼 짝을 맞춘다.

```python
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

# 저장: 모든 rank가 호출한다
msd, osd = get_state_dict(model, optimizer)
dcp.save({"model": msd, "optim": osd, "step": step}, checkpoint_id=f"ckpt/step{step}")

# 불러오기: 지금 구성(world size, fully_shard 여부)으로 모델·optimizer를 먼저 만든다
msd, osd = get_state_dict(model, optimizer)            # 지금 배치에 맞는 빈 틀
state = {"model": msd, "optim": osd, "step": 0}
dcp.load(state, checkpoint_id="ckpt/step5")           # 틀 안의 텐서를 제자리에서 채운다
set_state_dict(model, optimizer,
               model_state_dict=state["model"], optim_state_dict=state["optim"])
step = state["step"]                                   # 텐서가 아닌 값은 dict 값이 바뀐다
```

`Stateful` 프로토콜(`state_dict()`와 `load_state_dict()`를 가진 객체)을 쓰면 위의 get·set을 클래스 하나에 넣고 `dcp.save({"app": AppState(model, opt)})`처럼 객체를 바로 넘길 수도 있다. DCP는 저장하기 전에 `state_dict()`를, 불러온 뒤에 `load_state_dict()`를 부른다(`state_dict_saver.py`의 `_stateful_to_state_dict`). 공식 DCP 레시피가 이 방식을 쓴다.

## 5. 실습: world size 4로 저장하고 2와 1로 불러오기

### 5.1 실험 구성

- 모델: `TinyLM`(임베딩 1001×256, 블록 4개, 파라미터 2,617,833개), AdamW(lr 1e-3), fp32, CPU.
- 저장: world size 4, `fully_shard`(블록마다, 그리고 루트), 5 step 학습 뒤 `dcp.save`. 검증용으로 같은 시점의 전체 상태를 `full_state_dict=True`로 모아 rank 0이 `ref_full.pt`에 따로 저장했다. 저장 직후 한 step 더 학습한 loss도 적어 두었다.
- 데이터: step마다 고정 시드로 만든 전역 배치 8개(길이 32)를 rank 수로 나눈다. world size가 달라도 전역 배치가 같으므로 다음 step의 loss를 비교할 수 있다.
- 불러오기: world size 2와 1(`torchrun`, 둘 다 `fully_shard`), 그리고 분산 초기화 없이 일반 `nn.Module`. 세 경우 모두 2.2절의 resharding을 거친다.
- Windows용 PyTorch 2.11에는 libuv가 없어서 `torchrun`이 `use_libuv was requested but PyTorch was built without libuv support`로 멈춘다. `TCPStore`의 `use_libuv` 기본값을 `False`로 바꾸는 작은 래퍼(`trun.py`)로 띄웠다. [NCCL·Gloo 디버깅 글]({% post_url 2025-06-02-distributed-nccl-gloo-debugging %})과 같은 우회 방법이다.

불러오는 쪽에서 실제로 어떤 구간을 읽는지 보려고 `DefaultLoadPlanner`를 상속해 `emb.weight`의 `ReadItem`을 출력하게 했다.

```python
# load_any.py 일부 (import 생략)
class LoggingPlanner(DefaultLoadPlanner):
    # emb.weight를 채우려고 어떤 저장 chunk의 어느 구간을 읽는지 출력한다
    def create_local_plan(self):
        plan = super().create_local_plan()
        r = dist.get_rank() if dist.is_initialized() else 0
        for it in plan.items:
            if it.dest_index.fqn == "model.emb.weight":
                print(f"[rank {r}] read saved_chunk={it.storage_index.index} "
                      f"src_off={list(it.storage_offsets)} dst_off={list(it.dest_offsets)} len={list(it.lengths)}")
        return plan

rank, ws = init_dist()                       # torchrun이면 Gloo, 아니면 분산 없음
fsdp = dist.is_initialized()
m, opt = build(fsdp=fsdp)
msd, osd = get_state_dict(m, opt)
state = {"model": msd, "optim": osd, "step": 0}
dcp.load(state, checkpoint_id="ckpt/step5", planner=LoggingPlanner())
set_state_dict(m, opt, model_state_dict=state["model"], optim_state_dict=state["optim"])
w = m.emb.weight
loc = w.to_local().shape if fsdp else w.shape
print(f"[rank {rank}] ws={ws} step={state['step']} emb.weight local={tuple(loc)}")

# 검증: 전체 상태를 모아 ws=4 시점의 ref_full.pt와 비교하고, 한 step 더 학습한다
full = StateDictOptions(full_state_dict=True, cpu_offload=True)
fm = get_model_state_dict(m, options=full)
fo = get_optimizer_state_dict(m, opt, options=full)
if rank == 0:
    ref = torch.load("ckpt/ref_full.pt", weights_only=False)
    dm = max((fm[k] - ref["model"][k]).abs().max().item() for k in ref["model"])
    do = max((fo["state"][k][n] - v).abs().max().item()
             for k, st in ref["optim"]["state"].items() for n, v in st.items())
    print(f"모델 텐서 {len(ref['model'])}개 최대 차이 {dm:.3e}, optimizer 상태 최대 차이 {do:.3e}")
loss6 = train_step(m, opt, 5, rank, ws)
if rank == 0:
    ref6 = float(open("ckpt/ref_loss6.txt", encoding="utf-8").read())
    print(f"이어서 step 5 loss {loss6:.6f} (ws=4에서 이어 간 값 {ref6:.6f}, 차이 {abs(loss6-ref6):.1e})")
```

### 5.2 결과

world size 2(`trun.py --nproc-per-node 2 load_any.py`)의 출력이다. 표준 오류의 경고 줄은 뺐다.

```text
[rank 0] read saved_chunk=0 src_off=[0, 0] dst_off=[0, 0] len=[251, 256]
[rank 0] read saved_chunk=1 src_off=[0, 0] dst_off=[251, 0] len=[250, 256]
[rank 1] read saved_chunk=1 src_off=[250, 0] dst_off=[0, 0] len=[1, 256]
[rank 1] read saved_chunk=2 src_off=[0, 0] dst_off=[1, 0] len=[251, 256]
[rank 1] read saved_chunk=3 src_off=[0, 0] dst_off=[252, 0] len=[248, 256]
[rank 1] ws=2 step=5 emb.weight local=(500, 256)
[rank 0] ws=2 step=5 emb.weight local=(501, 256)
모델 텐서 27개 최대 차이 0.000e+00, optimizer 상태 최대 차이 0.000e+00
이어서 step 5 loss 7.110199 (ws=4에서 이어 간 값 7.110199, 차이 4.5e-07)
```

world size 2의 rank 0은 0~500행(501행)을 맡는다. 저장 chunk 0의 251행을 통째로 읽고 chunk 1에서는 앞 250행만 읽는다. chunk 1의 마지막 한 행(chunk 안 offset 250, 전체 500행)은 rank 1의 첫 행이 된다. rank 1은 그 한 행과 chunk 2·3 전체를 읽는다. `ReadItem` 다섯 개가 저장 chunk와 지금 shard의 겹침을 정확히 덮는다.

![ws=4 shard를 ws=2·1에서 읽는 구간](/assets/img/posts/pytorch-distributed-checkpoint/reshard.webp)
_그림 2. 위 출력의 ReadItem을 행 번호 위에 그린 것이다. 색은 저장 chunk, 굵은 테두리는 ws=2에서 각 rank가 맡는 구간이다. (출처: 직접 작성)_

world size 1과 분산 없는 일반 모델에서는 rank 0이 chunk 4개를 모두 읽는다.

```text
[rank 0] read saved_chunk=0 src_off=[0, 0] dst_off=[0, 0] len=[251, 256]
[rank 0] read saved_chunk=1 src_off=[0, 0] dst_off=[251, 0] len=[251, 256]
[rank 0] read saved_chunk=2 src_off=[0, 0] dst_off=[502, 0] len=[251, 256]
[rank 0] read saved_chunk=3 src_off=[0, 0] dst_off=[753, 0] len=[248, 256]
[rank 0] ws=1 step=5 emb.weight local=(1001, 256)
모델 텐서 27개 최대 차이 0.000e+00, optimizer 상태 최대 차이 0.000e+00
이어서 step 5 loss 7.110198 (ws=4에서 이어 간 값 7.110199, 차이 5.0e-07)
```

분산 초기화 없이 `labpy load_any.py`로 돌려도 출력은 같았다. 첫 줄에 `torch.distributed is disabled, unavailable or uninitialized, assuming the intent is to load in a single process.` 경고가 하나 더 나온다. `dcp.load`는 프로세스 그룹이 없으면 `no_dist=True`로 바꿔 혼자 읽는다(`state_dict_loader.py`의 `load`).

| 불러온 구성 | emb.weight 로컬 크기 | 파라미터 최대 차이 | Adam 상태 최대 차이 | 다음 step loss | ws=4 대비 차이 |
|---|---|---|---|---|---|
| ws=4에서 저장 직후 이어서 | (251, 256) 등 | – | – | 7.110199 | – |
| ws=2 (`fully_shard`) | (501, 256) / (500, 256) | 0 | 0 | 7.110199 | 4.5e-07 |
| ws=1 (`fully_shard`) | (1001, 256) | 0 | 0 | 7.110198 | 5.0e-07 |
| 분산 없음 (일반 모듈) | (1001, 256) | 0 | 0 | 7.110198 | 5.0e-07 |

파라미터와 optimizer 상태는 비트 단위로 같다. 다음 step loss의 1e-7 수준 차이는 체크포인트 탓이 아니다. rank 수가 바뀌면 rank마다 계산하는 배치 크기와 gradient 평균(reduce-scatter)의 덧셈 순서가 바뀐다. fp32 반올림 차이가 그 정도로 남는다.

## 6. 저장 시간과 메모리: rank 0 수집, dcp.save, async_save

같은 꼴의 모델을 키워(임베딩 8192, 너비 1024, MLP 4096, 블록 8개, 파라미터 83,951,616개) 세 방식을 비교했다. 체크포인트 크기는 모델과 AdamW 상태를 합쳐 약 961 MiB이다.

- (A) `get_state_dict(full_state_dict=True, cpu_offload=True)` 뒤 rank 0이 `torch.save`
- (B) `dcp.save`
- (C) `dcp.async_save`(기본 `AsyncCheckpointerType.THREAD`)

조건은 다음과 같다. world size 4, Gloo, CPU이고 다른 실험과 겹치지 않게 돌렸다. 방식마다 4회 저장해 첫 회는 워밍업으로 버리고 나머지 3회의 중앙값을 적었다. 시간은 `dist.barrier()` 뒤 `time.perf_counter()`로 쟀다. (C)의 "학습이 멈춘 시간"은 `async_save`가 반환할 때까지이고, "저장 완료"는 `future.result()`와 `barrier`까지이다. 메모리는 Windows의 프로세스 최대 working set(`psutil.Process().memory_info().peak_wset`)에서 저장 직전 RSS를 뺀 값이다. 방식마다 프로세스를 새로 띄웠다. 저장 위치는 4 rank 모두 같은 로컬 디스크(D: 드라이브)의 한 폴더이다.

```python
# bench_save.py 일부: 방식별 한 회 저장
dist.barrier(); t0 = time.perf_counter()
if method == "torchsave":
    msd, osd = get_state_dict(m, opt, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        torch.save({"model": msd, "optim": osd}, f"{path}/full.pt")
    del msd, osd
    dist.barrier(); t1 = t2 = time.perf_counter()
elif method == "dcp":
    msd, osd = get_state_dict(m, opt)
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=path)
    t1 = t2 = time.perf_counter()
else:
    msd, osd = get_state_dict(m, opt)
    fut = dcp.async_save({"model": msd, "optim": osd}, checkpoint_id=path)
    t1 = time.perf_counter()               # 학습 루프로 돌아오는 시점
    fut.result(); dist.barrier(); t2 = time.perf_counter()
```

```text
method=torchsave params=83,951,616 ws=4 저장 크기 960.8 MiB
  학습이 멈춘 시간 중앙값 2.399s ['2.399', '2.721', '2.337']
  저장 완료까지 중앙값 2.399s ['2.399', '2.721', '2.337']
  rank 0: 저장 전 RSS 1201 MiB, 최대 working set 2090 MiB (+888)
  rank 1: 저장 전 RSS 1201 MiB, 최대 working set 1291 MiB (+90)
  rank 2: 저장 전 RSS 1200 MiB, 최대 working set 1290 MiB (+90)
  rank 3: 저장 전 RSS 1207 MiB, 최대 working set 1291 MiB (+84)
method=dcp params=83,951,616 ws=4 저장 크기 961.9 MiB
  학습이 멈춘 시간 중앙값 1.004s ['1.034', '0.957', '1.004']
  저장 완료까지 중앙값 1.004s ['1.034', '0.957', '1.004']
  rank 0: 저장 전 RSS 1200 MiB, 최대 working set 1290 MiB (+90)
  rank 1: 저장 전 RSS 1201 MiB, 최대 working set 1291 MiB (+90)
  rank 2: 저장 전 RSS 1202 MiB, 최대 working set 1292 MiB (+90)
  rank 3: 저장 전 RSS 1201 MiB, 최대 working set 1291 MiB (+90)
method=async params=83,951,616 ws=4 저장 크기 961.9 MiB
  학습이 멈춘 시간 중앙값 0.117s ['0.117', '0.140', '0.114']
  저장 완료까지 중앙값 1.168s ['1.168', '1.244', '1.115']
  rank 0: 저장 전 RSS 1202 MiB, 최대 working set 1407 MiB (+205)
  rank 1: 저장 전 RSS 1202 MiB, 최대 working set 1415 MiB (+212)
  rank 2: 저장 전 RSS 1202 MiB, 최대 working set 1414 MiB (+212)
  rank 3: 저장 전 RSS 1201 MiB, 최대 working set 1410 MiB (+210)
```

| 방식 | 학습이 멈춘 시간 | 저장 완료까지 | rank 0 메모리 증가 | rank 1 메모리 증가 |
|---|---|---|---|---|
| (A) rank 0 수집 + `torch.save` | 2.399 s | 2.399 s | 888 MiB | 90 MiB |
| (B) `dcp.save` | 1.004 s | **1.004 s** | **90 MiB** | **90 MiB** |
| (C) `dcp.async_save` | **0.117 s** | 1.168 s | 205 MiB | 212 MiB |

![저장 방식별 시간과 메모리](/assets/img/posts/pytorch-distributed-checkpoint/save_bench.webp)
_그림 3. 84M 파라미터 모델과 AdamW 상태(961 MiB)를 4 rank가 저장할 때의 시간(왼쪽)과 메모리 증가(오른쪽). (출처: 직접 작성)_

결과를 방식별로 보면 이렇다.

- (A)에서 rank 0만 888 MiB가 늘었다. 체크포인트 전체 크기(960.8 MiB)에 가깝다. 다른 rank와 (B)의 모든 rank에서 보이는 90 MiB는 저장 방식과 관계없이 같다. 최대 working set은 프로세스가 시작한 뒤의 최댓값이라 저장 직전 학습 step의 일시 메모리가 섞인 값으로 보인다. 저장 자체로 늘어난 메모리는 (A)의 rank 0에서 약 800 MiB이고 (B)에서는 거의 없다.
- (B)는 (A)보다 2.4배 빨랐다. 쓰기를 4 rank가 나눴고 rank 0으로 모으는 통신이 없다. 같은 디스크 하나에 쓰는 환경이라 병렬 쓰기의 이득은 제한적이다. 노드마다 저장 장치가 있거나 병렬 파일시스템을 쓰면 차이가 더 벌어질 수 있다. 이 환경에서는 측정하지 못했다.
- (C)는 학습 루프를 0.117 s만 멈췄다. 이 시간에 shard를 staging 버퍼로 복사하고, 실제 쓰기는 백그라운드 스레드가 한다. 대신 rank마다 메모리가 더 든다. 여기서는 기준선 90 MiB보다 약 120 MiB 더 늘었다. rank당 shard(약 240 MiB)의 절반 정도이다. 사본이 한순간에 다 올라가지 않았거나 working set 측정이 일부를 놓친 것으로 보이지만 원인은 확인하지 못했다. 공식 레시피에는 비동기 저장이 rank당 체크포인트 크기만큼 CPU 메모리를 더 쓴다고 적혀 있다. 끝까지 걸린 시간은 (B)보다 약간 길었다. 이 실험에서는 텐서가 CPU에 있으므로 staging이 CPU→CPU 복사이다. GPU 학습이라면 staging이 GPU→CPU 복사가 되고, 쓰기와 다음 step의 계산이 겹친다.

PyTorch의 DCP 비동기 저장 레시피는 학습이 멈추는 시간을 줄이려면 `async_save`를 쓰라고 권한다. 레시피의 예제는 다음 `async_save`를 부르기 전에 이전 future의 `result()`를 기다린다. 레시피는 비동기 요청을 한 번에 하나로 제한하는 것이 의도된 설계라고 설명한다. 소스 주석에는 이 기능이 실험적(experimental)이라고 적혀 있다(`state_dict_saver.py`의 `async_save`). 프로세스 그룹에 CPU 백엔드가 없으면 `A CPU backend must be enabled for async save; try initializing process group with 'cpu:gloo,cuda:nccl'` 오류가 난다. NCCL만으로 초기화한 GPU 학습에서는 `init_process_group("cpu:gloo,cuda:nccl")`처럼 CPU 백엔드를 같이 등록해야 한다.

## 7. 단일 파일로 바꾸기: dcp_to_torch_save

학습이 끝난 체크포인트를 추론 서버나 Hugging Face 변환 스크립트에 넘길 때는 파일 하나가 편하다. `torch.distributed.checkpoint.format_utils`에 변환 함수가 있다.

```python
# convert.py
import torch
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
from common import TinyLM
dcp_to_torch_save("ckpt/step5", "ckpt/step5_full.pt")
sd = torch.load("ckpt/step5_full.pt", weights_only=False)
print("최상위 키:", list(sd))
print("model 텐서 수:", len(sd["model"]), "| optim 키:", list(sd["optim"]))
print("step:", sd["step"])
m = TinyLM()
print(m.load_state_dict(sd["model"]))
ref = torch.load("ckpt/ref_full.pt", weights_only=False)
print("ref와 최대 차이:", max((m.state_dict()[k] - ref["model"][k]).abs().max().item() for k in ref["model"]))
```

```text
최상위 키: ['model', 'optim', 'step']
model 텐서 수: 27 | optim 키: ['state', 'param_groups']
step: 5
<All keys matched successfully>
ref와 최대 차이: 0.0
```

`dcp_to_torch_save`는 빈 dict와 `_EmptyStateDictLoadPlanner`로 `_load_state_dict(..., no_dist=True)`를 부른다(`format_utils.py`). 틀 없이 `.metadata`에 있는 모든 항목을 전체 크기로 만들어 읽고, 펼쳤던 키를 다시 중첩 dict로 되돌린다. 그래서 저장할 때의 `{"model", "optim", "step"}` 구조가 그대로 돌아온다. 소스 설명대로 전체 상태를 한 프로세스 메모리에 올리므로 한 rank에서만 돌린다. 반대 방향인 `torch_save_to_dcp`도 있다. 명령줄로도 쓸 수 있다.

```bash
python -m torch.distributed.checkpoint.format_utils dcp_to_torch save_dir/ model.pt
```

```text
usage: format_utils.py [-h] {torch_to_dcp,dcp_to_torch} src dst

positional arguments:
  {torch_to_dcp,dcp_to_torch}
                        Conversion mode
  src                   Path to the source model
  dst                   Path to the destination model

options:
  -h, --help            show this help message and exit
```

## 8. FSDP 없이 DDP만 쓴다면

DDP에서는 모든 rank가 같은 파라미터 전체를 가진다. 이때는 [DP에서 DDP로 옮기기]({% post_url 2025-05-29-pytorch-dp-to-ddp-migration %})에서 본 것처럼 rank 0이 `model.module.state_dict()`를 `torch.save` 하고 `barrier`로 기다리면 된다. 저장 파일에는 shard 경계가 없으므로 rank 수가 바뀌어도 그대로 불러온다. 같은 DDP 모델을 DCP로 저장하면 무엇이 달라지는지 확인했다.

```python
# ddp_dedup.py 일부
m, _ = build(fsdp=False); ddp = DDP(m)
sd = get_model_state_dict(ddp)                   # 'module.' 접두사가 빠진 일반 텐서
for name, planner in [("balanced", DefaultSavePlanner()),
                      ("lowest", DefaultSavePlanner(dedup_save_to_lowest_rank=True))]:
    dcp.save(sd, checkpoint_id=f"ckpt_ddp/{name}", planner=planner)
    # rank 0이 파일 크기를 출력
if rank == 0:
    torch.save(m.state_dict(), "ckpt_ddp/rank0.pt")
```

```text
[rank 2] 키 예: ['emb.weight', 'blocks.0.norm.weight'], type=Tensor
[rank 0] 키 예: ['emb.weight', 'blocks.0.norm.weight'], type=Tensor
[rank 1] 키 예: ['emb.weight', 'blocks.0.norm.weight'], type=Tensor
[rank 3] 키 예: ['emb.weight', 'blocks.0.norm.weight'], type=Tensor
balanced .metadata=0.01MiB, __0_0.distcp=2.99MiB, __1_0.distcp=2.03MiB, __2_0.distcp=2.99MiB, __3_0.distcp=2.02MiB
lowest .metadata=0.01MiB, __0_0.distcp=10.03MiB, __1_0.distcp=0.00MiB, __2_0.distcp=0.00MiB, __3_0.distcp=0.00MiB
rank0 torch.save: 9.99MiB
```

모든 rank가 같은 텐서를 내놓았는데도 합계는 약 10 MiB로, 한 벌만 저장되었다. 2.1절의 중복 제거(`dedup_save_plans`)가 같은 키의 항목을 한 rank에만 남긴 결과이다. 기본 설정에서는 지금까지 배정된 바이트가 가장 적은 rank에 항목을 주므로 쓰기가 4 rank에 나뉜다. `dedup_save_to_lowest_rank=True`로 하면 rank 0이 전부 쓴다. 파일 크기는 rank 0 `torch.save`(9.99 MiB)와 거의 같다.

DDP에서 DCP를 써서 얻는 이득은 쓰기를 나눌 수 있고 나중에 FSDP로 바꿨을 때 같은 체크포인트를 resharding으로 불러올 수 있다는 정도이다. 모델이 한 GPU에 들어가고 저장이 병목이 아니면 rank 0 저장으로 충분하다.

### ZeRO-1(ZeroRedundancyOptimizer)의 경우

[ZeRO 글]({% post_url 2025-09-03-distributed-zero-stages %})의 `ZeroRedundancyOptimizer`는 파라미터는 복제하고 optimizer 상태만 rank별로 나눈다. 이 optimizer는 DTensor를 쓰지 않으므로 DCP resharding 대상이 아니다. 대신 자체 경로가 있다. 저장할 때 모든 rank가 `consolidate_state_dict(to=0)`을 불러 rank 0에 전체 상태를 모은다. 불러올 때는 전체 상태를 `load_state_dict`에 넘기면 지금의 world size에 맞춰 다시 나뉜다. world size 4에서 저장하고 2에서 불러왔다.

```python
# zero_reshard.py 일부
opt = ZeroRedundancyOptimizer(ddp.parameters(), optimizer_class=torch.optim.AdamW, lr=1e-3)
if mode == "save":                                   # ws=4
    for s in range(5): loss = train_step(ddp, opt, s, rank, ws)
    local = sum(len(v) for v in opt.optim.state_dict()["state"].values())
    print(f"[rank {rank}] 이 rank가 가진 Adam 상태 텐서 {local}개 / 파라미터 {len(list(m.parameters()))}개")
    opt.consolidate_state_dict(to=0)                 # 모든 rank가 불러야 한다
    if rank == 0:
        torch.save({"model": m.state_dict(), "optim": opt.state_dict()}, "ckpt/zero_full.pt")
else:                                                # ws=2
    ck = torch.load("ckpt/zero_full.pt", weights_only=False)
    m.load_state_dict(ck["model"]); opt.load_state_dict(ck["optim"])
```

```text
[rank 0] 이 rank가 가진 Adam 상태 텐서 9개 / 파라미터 27개
[rank 1] 이 rank가 가진 Adam 상태 텐서 9개 / 파라미터 27개
[rank 2] 이 rank가 가진 Adam 상태 텐서 27개 / 파라미터 27개
[rank 3] 이 rank가 가진 Adam 상태 텐서 36개 / 파라미터 27개
ws=4 이어서 step 5 loss 7.110198
[rank 0] 불러온 뒤 이 rank의 Adam 상태 텐서 36개
[rank 1] 불러온 뒤 이 rank의 Adam 상태 텐서 45개
ws=2 이어서 step 5 loss 7.110199
```

파라미터 하나에 상태 텐서가 3개(`step`·`exp_avg`·`exp_avg_sq`)이므로 81개가 world size 4에서는 9·9·27·36개, 2에서는 36·45개로 나뉘었다. `ZeroRedundancyOptimizer`는 파라미터를 텐서 단위로 rank에 배정하므로 개수가 고르지 않다. 다음 step의 loss는 world size 4에서 이어 간 값과 1e-6 안에서 같다. 이 경로에는 rank 0이 optimizer 상태 전체를 메모리에 올리는 6장 (A) 방식과 같은 한계가 있다.

## 9. 함정과 체크리스트

### 함정 1: 새 optimizer의 state_dict()를 틀로 쓰면 아무것도 안 읽힌다

`dcp.load`는 틀에 있는 키만 채운다. 막 만든 AdamW의 `state_dict()`에는 상태가 없다.

```python
# pitfall_optim.py
m = TinyLM(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
raw = opt.state_dict()
print("opt.state_dict() state 항목 수:", len(raw["state"]))
try:
    dcp.load({"optim": raw}, checkpoint_id="ckpt/step5")
    print("오류 없이 끝남. 불러온 뒤 state 항목 수:", len(raw["state"]))
except Exception as e:
    print("오류:", type(e).__name__, str(e)[:200])
tmpl = get_optimizer_state_dict(m, opt)
print("get_optimizer_state_dict 틀 state 항목 수:", len(tmpl["state"]), "| 예:", list(tmpl["state"])[:1],
      list(tmpl["state"]["emb.weight"]))
```

```text
opt.state_dict() state 항목 수: 0
오류 없이 끝남. 불러온 뒤 state 항목 수: 0
get_optimizer_state_dict 틀 state 항목 수: 27 | 예: ['emb.weight'] ['step', 'exp_avg', 'exp_avg_sq']
```

오류 없이 끝나지만 Adam 모멘텀이 0에서 다시 시작한다. 재개 직후 학습 곡선이 튀고 나서야 알아차린다. 틀은 항상 `get_state_dict`·`get_optimizer_state_dict`로 만든다.

### 함정 2: 모든 rank가 호출해야 한다

`save`·`load`는 내부에서 `gather_object`·`scatter_object`·`all_gather`를 부르는 집합 연산이다. `if rank == 0: dcp.save(...)`처럼 쓰면 rank 0이 다른 rank를 기다리다 timeout까지 멈춘다. `full_state_dict=True`의 `get_state_dict`, `consolidate_state_dict`도 같다. 멈춤을 진단하는 방법은 [NCCL·Gloo 디버깅 글]({% post_url 2025-06-02-distributed-nccl-gloo-debugging %})에 있다.

### 함정 3: 경로는 모든 rank가 같은 폴더를 봐야 한다

rank마다 자기 파일을 쓰고, rank 0이 `.metadata`를 쓴다. 노드가 여러 대라면 `checkpoint_id`가 공유 파일시스템의 같은 경로여야 한다. 노드마다 로컬 디스크에 쓰면 rank 0 노드에만 `.metadata`가 생기고, 다른 노드의 `.distcp`는 흩어진다. 불러올 때도 모든 rank가 `.metadata`와 필요한 `.distcp`를 읽을 수 있어야 한다. 멀티노드 구성은 [멀티노드 학습 환경 구성]({% post_url 2026-01-05-distributed-multinode-setup %})을 참고한다.

### 함정 4: 버전 간 호환은 보장되지 않는다

`dcp.save` 설명에 "PyTorch 버전 사이에서 저장된 state_dict의 하위 호환을 보장하지 않는다"는 경고가 있다. 오래 보관할 최종 모델은 `dcp_to_torch_save`나 safetensors처럼 형식이 고정된 파일로 따로 남긴다. `use_collectives=False` 옵션은 저장 형식 자체를 바꾸므로(rank별 `__{rank}.metadata`) 실험적이라고 적혀 있다.

### 체크리스트

- 저장과 불러오기 모두 `get_state_dict` → `dcp.save`/`dcp.load` → `set_state_dict` 순서를 지킨다.
- 불러오기 전에 지금 구성(world size, `fully_shard` 적용, optimizer 생성)을 먼저 끝낸다. 틀의 텐서 전체 크기는 저장할 때와 같아야 한다.
- 텐서가 아닌 값(step, epoch, RNG 상태, 스케줄러)도 같은 dict에 넣는다. 불러온 뒤에는 dict의 값을 다시 읽는다.
- `async_save`를 쓰면 다음 저장 전에 이전 future를 기다리고, 프로세스 그룹에 CPU 백엔드를 등록한다.
- 배포용 파일이 필요하면 학습이 끝난 뒤 한 프로세스에서 `dcp_to_torch_save`로 바꾼다.
- DDP만 쓰고 모델이 작으면 rank 0 `torch.save`로 충분하다.

## 10. 정리

- rank 0에 모아 `torch.save`하는 방식에서는 rank 0 메모리가 체크포인트 전체만큼 늘고 쓰기가 한 곳에 몰린다. 이 실험에서 888 MiB, 2.40 s였다.
- DCP는 rank마다 자기 shard를 `__{rank}_{n}.distcp`에 쓰고, 텐서마다 chunk의 offset·size를 `.metadata`에 적는다. 같은 조건에서 메모리 증가가 거의 없었고 1.00 s가 걸렸다. `async_save`는 학습을 0.117 s만 멈췄다.
- 불러올 때는 지금의 shard와 저장된 chunk의 겹침을 계산해 `ReadItem`을 만든다. world size 4로 저장한 체크포인트를 2·1·분산 없음으로 불러와도 파라미터와 Adam 상태가 비트 단위로 같았다.
- 모델·optimizer와 dict 사이의 변환은 `get_state_dict`·`set_state_dict`가 맡는다. 키를 FQN으로 통일하고 빈 optimizer 상태의 틀을 만든다.

다음 글은 [AMP 내부 동작: autocast와 GradScaler]({% post_url 2026-01-13-pytorch-amp-gradscaler %})이다. 저장할 때 `GradScaler`의 scale 값도 같은 dict에 넣어야 재개 직후 loss scale이 처음부터 다시 맞춰지지 않는다.

## 참고 자료

- PyTorch 문서, Distributed Checkpoint - torch.distributed.checkpoint: <https://docs.pytorch.org/docs/stable/distributed.checkpoint.html>
- PyTorch 튜토리얼, Getting Started with Distributed Checkpoint (DCP): <https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html>
- PyTorch 튜토리얼, Asynchronous Saving with Distributed Checkpoint (DCP): <https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html>
- PyTorch 소스, `torch/distributed/checkpoint/state_dict_saver.py`(`save`, `async_save`, `_save_state_dict`): <https://github.com/pytorch/pytorch/blob/main/torch/distributed/checkpoint/state_dict_saver.py>
- PyTorch 소스, `torch/distributed/checkpoint/state_dict_loader.py`(`load`, `_load_state_dict`): <https://github.com/pytorch/pytorch/blob/main/torch/distributed/checkpoint/state_dict_loader.py>
- PyTorch 소스, `torch/distributed/checkpoint/default_planner.py`(`create_default_local_load_plan`, `create_default_global_save_plan`): <https://github.com/pytorch/pytorch/blob/main/torch/distributed/checkpoint/default_planner.py>
- PyTorch 소스, `torch/distributed/checkpoint/planner_helpers.py`(`create_read_items_for_chunk_list`): <https://github.com/pytorch/pytorch/blob/main/torch/distributed/checkpoint/planner_helpers.py>
- PyTorch 소스, `torch/distributed/checkpoint/_dedup_save_plans.py`: <https://github.com/pytorch/pytorch/blob/main/torch/distributed/checkpoint/_dedup_save_plans.py>
- PyTorch 소스, `torch/distributed/checkpoint/filesystem.py`(`FileSystemWriter`, `.distcp`, `.metadata`): <https://github.com/pytorch/pytorch/blob/main/torch/distributed/checkpoint/filesystem.py>
- PyTorch 소스, `torch/distributed/checkpoint/state_dict.py`(`get_state_dict`, `set_state_dict`, `StateDictOptions`): <https://github.com/pytorch/pytorch/blob/main/torch/distributed/checkpoint/state_dict.py>
- PyTorch 소스, `torch/distributed/checkpoint/format_utils.py`(`dcp_to_torch_save`): <https://github.com/pytorch/pytorch/blob/main/torch/distributed/checkpoint/format_utils.py>
- PyTorch 문서, ZeroRedundancyOptimizer: <https://docs.pytorch.org/docs/stable/distributed.optim.html>
