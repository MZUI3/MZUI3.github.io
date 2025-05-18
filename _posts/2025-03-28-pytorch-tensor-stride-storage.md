---
title: "[PyTorch] 텐서의 stride와 storage: view가 복사 없이 동작하는 원리"
date: 2025-03-28 21:45:00 +0900
last_modified_at: 2025-04-22 23:29:00 +0900
categories: [PyTorch, Tensor & Memory]
tags: [pytorch, tensor, stride, storage, view, as-strided, memory-layout, serialization]
description: "PyTorch 텐서는 storage, offset, size, stride 네 값으로 메모리를 읽는다. transpose·슬라이싱·expand·unfold·as_strided가 stride만 바꿔 복사 없이 모양을 바꾸는 과정과, 그 결과로 생기는 in-place 전파·겹침 쓰기·torch.save 파일 크기 문제를 실험으로 확인한다."
math: true
---

> - **다루는 API**: `Tensor.untyped_storage`, `Tensor.storage_offset`, `Tensor.stride`, `Tensor.data_ptr`, `Tensor.view`, `Tensor.reshape`, `Tensor.expand`, `Tensor.unfold`, `torch.as_strided`, `torch.save`
{: .prompt-tip }

> 전치한 행렬 `x.t()`의 원소 하나를 고쳤는데 원본 `x`가 바뀌었다. 4 MB짜리 텐서에서 10행만 잘라 `torch.save`로 저장했는데 파일이 여전히 4 MB이다. 같은 `reshape` 호출이 어떤 때는 원본과 메모리를 공유하고 어떤 때는 새 메모리를 만든다. 세 현상은 모두 텐서가 데이터를 직접 들고 있지 않고 storage를 "읽는 방법"만 들고 있어서 생긴다.

## 1. 문제 재현: view를 고치면 원본이 바뀐다

`x.t()`로 만든 텐서를 고친 뒤 원본과 `clone()`으로 만든 복사본을 비교한다.

```python
# e3_share.py (앞부분)
import torch

x = torch.zeros(3, 4)
v = x.t()            # view
c = x.t().clone()    # 복사
v[0, 1] = 7.0        # view를 고치면
print("x:\n", x)
print("c[0, 1] =", c[0, 1].item())
print("x._version, v._version:", x._version, v._version)
print("v._base is x:", v._base is x)
```

```text
x:
 tensor([[0., 0., 0., 0.],
        [7., 0., 0., 0.],
        [0., 0., 0., 0.]])
c[0, 1] = 0.0
x._version, v._version: 1 1
v._base is x: True
```

`v[0, 1]`에 쓴 값이 `x[1, 0]`에 나타난다. `v`는 `x`와 같은 메모리를 다른 순서로 읽는 view이기 때문이다. `clone()`으로 만든 `c`는 따로 메모리를 받았으므로 그대로 0이다. 버전 카운터 `_version`이 두 텐서에서 함께 1로 올라간 것도 둘이 하나의 메모리를 공유한다는 표시이다. `_base`는 view가 어느 텐서에서 나왔는지 가리킨다.

이 동작을 이해하려면 텐서 객체가 무엇을 들고 있는지부터 봐야 한다.

## 2. 텐서 = storage + offset + size + stride

PyTorch 텐서의 C++ 구현체 `c10::TensorImpl`은 데이터를 직접 갖지 않는다. 설치된 헤더 `torch/include/c10/core/TensorImpl.h`를 보면 텐서가 들고 있는 값은 다음과 같다.

- `storage_`: 실제 바이트가 있는 1차원 메모리 덩어리(`c10::Storage` → `StorageImpl`). 여러 텐서가 하나의 storage를 공유할 수 있다.
- `storage_offset_`: storage에서 이 텐서의 첫 원소가 몇 번째 원소 위치에 있는지.
- `sizes_and_strides_`: 차원별 크기(size)와 보폭(stride). stride는 그 차원 인덱스를 1 늘릴 때 storage에서 몇 원소를 건너뛰는지이다.

`stride()`, `storage_offset()` 같은 파이썬 API는 이 필드를 그대로 돌려준다. PyTorch 2.x에서는 dtype이 없는 바이트 덩어리를 돌려주는 `untyped_storage()`로 storage에 접근하는 것이 표준이다(`TypedStorage`는 deprecated이다).

### 2.1 직접 출력해 보기

```python
# e1_basics.py
import torch

x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
s = x.untyped_storage()
print("size        :", tuple(x.shape))
print("stride      :", x.stride())
print("offset      :", x.storage_offset())
print("storage 바이트:", s.nbytes(), "| 원소 크기:", x.element_size())
print("data_ptr 차이:", x.data_ptr() - s.data_ptr())

# 슬라이스: 같은 storage, offset만 다름
y = x[1:, 2:]
print("\ny = x[1:, 2:]")
print("size/stride/offset:", tuple(y.shape), y.stride(), y.storage_offset())
print("같은 storage?    :", y.untyped_storage().data_ptr() == s.data_ptr())
print("data_ptr 차이(B) :", y.data_ptr() - s.data_ptr())

# 주소 공식으로 원소 직접 찾기
flat = torch.frombuffer(bytearray(bytes(s)), dtype=torch.float32)  # storage 내용 복사본
def at(t, idx):
    pos = t.storage_offset() + sum(i * st for i, st in zip(idx, t.stride()))
    return pos, flat[pos].item()
for idx in [(0, 0), (1, 1), (1, 0)]:
    pos, v = at(y, idx)
    print(f"y{idx}: storage[{pos}] = {v}  | y[idx] = {y[idx].item()}")
```

```text
size        : (3, 4)
stride      : (4, 1)
offset      : 0
storage 바이트: 48 | 원소 크기: 4
data_ptr 차이: 0

y = x[1:, 2:]
size/stride/offset: (2, 2) (4, 1) 6
같은 storage?    : True
data_ptr 차이(B) : 24
y(0, 0): storage[6] = 6.0  | y[idx] = 6.0
y(1, 1): storage[11] = 11.0  | y[idx] = 11.0
y(1, 0): storage[10] = 10.0  | y[idx] = 10.0
```

`x`는 3×4 행렬이지만 storage는 12개 float(48바이트)가 한 줄로 놓인 덩어리이다. 행 방향 stride가 4인 이유는 한 행이 4원소이기 때문이다. `x[1:, 2:]`는 새 메모리를 만들지 않는다. 같은 storage를 가리키면서 offset만 6으로 바꾼다. `Tensor.data_ptr()`은 storage 시작 주소에 `offset × 원소 크기`를 더한 값이므로 24바이트(= 6 × 4) 차이가 난다.

### 2.2 주소 공식

인덱스 $$(i_0, i_1, \dots, i_{n-1})$$의 원소가 storage에서 놓인 위치는 다음과 같다.

$$
\text{pos} = \text{offset} + \sum_{k=0}^{n-1} i_k \cdot \text{stride}_k,
\qquad
\text{addr} = \text{storage.data\_ptr()} + \text{itemsize} \cdot \text{pos}
$$

위 출력의 마지막 세 줄이 이 공식을 손으로 계산한 결과이다. `y[1, 0]`은 $$6 + 1 \cdot 4 + 0 \cdot 1 = 10$$번째 원소이고 실제 인덱싱 결과와 같다.

![storage, offset, stride로 슬라이스를 읽는 방법](/assets/img/posts/pytorch-tensor-stride-storage/storage-offset-stride.webp)
_그림 1. x[1:, 2:]는 같은 storage에서 offset 6부터 stride (4, 1)로 읽는다. 행 하나를 내려가면 storage에서 4칸을 건너뛴다. (출처: 직접 작성)_

모든 차원에서 $$\text{stride}_k = \prod_{j>k} \text{size}_j$$가 성립하면(크기 1인 차원은 무시) 원소가 행 우선(row-major) 순서로 빈틈없이 놓인 것이고, 이를 contiguous라고 부른다. `x`의 `(4, 1)`이 그렇다. `y`도 stride는 `(4, 1)`이지만 size가 `(2, 2)`이므로 contiguous stride는 `(2, 1)`이어야 한다. 그래서 `y`는 contiguous가 아니다. contiguous 판정과 메모리 포맷은 [다음 글]({% post_url 2025-04-01-pytorch-contiguous-channels-last %})에서 자세히 다룬다.

## 3. 연산별 stride 변화

view 연산은 storage는 그대로 두고 (size, stride, offset) 세 값만 새로 계산한다. 2×3×4 텐서에 여러 연산을 적용하고 결과 텐서의 메타데이터와 storage 공유 여부를 표로 찍는다.

```python
# e2_ops.py
import torch

x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
base = x.untyped_storage().data_ptr()

def row(name, t):
    same = t.untyped_storage().data_ptr() == base
    print(f"{name:<28}{str(tuple(t.shape)):<14}{str(t.stride()):<14}{t.storage_offset():<5}"
          f"{'공유' if same else '복사':<5}{t.is_contiguous()}")

print(f"{'연산':<28}{'size':<14}{'stride':<14}{'off':<5}{'저장':<5}contig")
row("x", x)
row("x.transpose(0, 2)", x.transpose(0, 2))
row("x.permute(2, 0, 1)", x.permute(2, 0, 1))
row("x.mT", x.mT)
row("x[:, 1:, ::2]", x[:, 1:, ::2])
row("x[1]", x[1])
row("x[..., 1]", x[..., 1])
row("x.narrow(2, 1, 2)", x.narrow(2, 1, 2))
row("x.unsqueeze(1)", x.unsqueeze(1))
row("x[0, 0].expand(3, 4)", x[0, 0].expand(3, 4))
row("x.view(6, 4)", x.view(6, 4))
row("x.flatten()", x.flatten())
row("x[0].diagonal()", x[0].diagonal())
row("x[0, 0].unfold(0, 2, 1)", x[0, 0].unfold(0, 2, 1))
row("x.transpose(1,2).reshape(2,12)", x.transpose(1, 2).reshape(2, 12))
row("x.flip(2)", x.flip(2))
row("x.transpose(0,2).contiguous()", x.transpose(0, 2).contiguous())
```

```text
연산                          size          stride        off  저장   contig
x                           (2, 3, 4)     (12, 4, 1)    0    공유   True
x.transpose(0, 2)           (4, 3, 2)     (1, 4, 12)    0    공유   False
x.permute(2, 0, 1)          (4, 2, 3)     (1, 12, 4)    0    공유   False
x.mT                        (2, 4, 3)     (12, 1, 4)    0    공유   False
x[:, 1:, ::2]               (2, 2, 2)     (12, 4, 2)    4    공유   False
x[1]                        (3, 4)        (4, 1)        12   공유   True
x[..., 1]                   (2, 3)        (12, 4)       1    공유   False
x.narrow(2, 1, 2)           (2, 3, 2)     (12, 4, 1)    1    공유   False
x.unsqueeze(1)              (2, 1, 3, 4)  (12, 12, 4, 1)0    공유   True
x[0, 0].expand(3, 4)        (3, 4)        (0, 1)        0    공유   False
x.view(6, 4)                (6, 4)        (4, 1)        0    공유   True
x.flatten()                 (24,)         (1,)          0    공유   True
x[0].diagonal()             (3,)          (5,)          0    공유   False
x[0, 0].unfold(0, 2, 1)     (3, 2)        (1, 1)        0    공유   False
x.transpose(1,2).reshape(2,12)(2, 12)       (12, 1)       0    복사   True
x.flip(2)                   (2, 3, 4)     (12, 4, 1)    0    복사   True
x.transpose(0,2).contiguous()(4, 3, 2)     (6, 2, 1)     0    복사   True
```

이름이 긴 줄은 열이 밀려 있지만 출력 그대로 실었다. 연산 종류별로 stride가 바뀌는 규칙을 정리하면 다음과 같다.

| 연산 | size 변화 | stride 변화 | offset 변화 | 복사 |
|---|---|---|---|---|
| `transpose(a, b)` / `permute` / `.mT` | 차원 순서 교환 | 같은 순서로 교환 | 없음 | 없음 |
| 슬라이싱 `start:stop:step` | 개수만큼 줄어듦 | `stride × step` | `+ start × stride` | 없음 |
| 정수 인덱싱 `x[1]` | 그 차원 제거 | 그 차원 제거 | `+ 1 × stride` | 없음 |
| `unsqueeze(d)` | 크기 1 차원 추가 | 아무 값(이웃 값) | 없음 | 없음 |
| `expand` | 크기 1 → n | 그 차원을 **0**으로 | 없음 | 없음 |
| `diagonal()` | 대각 길이 | 두 stride의 합 | 없음 | 없음 |
| `unfold(d, size, step)` | 창 개수, 창 크기 차원 추가 | `stride_d × step`, `stride_d` | 없음 | 없음 |
| `view` / `flatten` / `reshape`(가능할 때) | 새 모양 | 새 모양에 맞게 다시 계산 | 없음 | 없음 |
| `reshape`(불가능할 때), `flip`, `contiguous()` | 새 모양 / 그대로 | 새 contiguous stride | 0 | **있음** |

몇 가지는 설명이 더 필요하다.

- 슬라이싱 `x[:, 1:, ::2]`는 1번 차원에서 1칸 들어가므로 offset이 $$1 \times 4 = 4$$가 되고, 2번 차원은 2칸씩 건너뛰므로 stride가 $$1 \times 2 = 2$$가 된다. 음수 step은 PyTorch가 지원하지 않는다. 역순이 필요하면 `flip`을 써야 하고, `flip`은 표에서 보듯 복사한다.
- `diagonal()`은 `(i, i)` 원소만 읽으므로 한 칸 이동할 때 행과 열을 동시에 하나씩 넘는다. 그래서 stride가 $$4 + 1 = 5$$이다.
- `expand`는 size 1인 차원을 n으로 늘리면서 stride를 0으로 둔다. 주소 공식에서 그 차원 인덱스가 무엇이든 위치가 변하지 않으므로 n개의 행이 모두 같은 메모리를 읽는다. `torch/_refs/__init__.py`의 `expand` 참조 구현 주석에 "in == 1 -> size = out, stride = 0" 규칙이 적혀 있다. broadcasting 연산이 큰 텐서를 만들지 않고 동작하는 것도 내부에서 같은 방식으로 stride 0 view를 쓰기 때문이다.
- `unfold`는 `_refs/__init__.py`에서 shape와 stride를 계산한 뒤 `self.as_strided(shape, strides)`를 부르는 것으로 구현되어 있다. 길이 4 벡터의 크기 2 창을 1칸씩 밀면 stride가 `(1, 1)`이 되어 이웃한 창이 원소를 공유한다.

![같은 storage를 읽는 네 가지 view](/assets/img/posts/pytorch-tensor-stride-storage/four-views.webp)
_그림 2. 칸 안의 숫자는 storage 위치이다. 전치는 같은 원소를 다른 순서로 읽고, expand와 슬라이딩 윈도는 같은 원소를 여러 칸에서 읽는다. (출처: 직접 작성)_

그림 2의 오른쪽 두 경우처럼 여러 인덱스가 같은 storage 위치를 가리키면 그 텐서에 내부 겹침(internal overlap)이 있다고 한다. 읽을 때는 문제가 없지만 쓸 때 문제가 된다. 6장에서 다룬다.

## 4. view와 원본 공유: in-place 전파와 clone

1장의 실험 결과는 이 구조로 바로 설명된다. `v = x.t()`는 storage를 공유하므로 `v[0, 1]`이 가리키는 위치는 $$0 + 0 \cdot 1 + 1 \cdot 4 = 4$$번째 원소이고 `x[1, 0]`의 위치와 같다.

같은 storage를 쓰는 텐서는 버전 카운터도 공유한다. autograd가 backward에 필요한 텐서가 in-place로 바뀌었는지 검사할 때 이 카운터를 본다. 계산 그래프와 버전 카운터의 관계는 [계산 그래프 따라가기]({% post_url 2025-04-22-pytorch-autograd-graph-internals %})에서 다룬다.

`expand`로 만든 텐서는 경우가 조금 다르다. 같은 원소가 여러 번 나타나므로 in-place 연산을 하면 한 위치에 여러 번 쓰게 된다.

```python
# e3_share.py (뒷부분)
b = torch.tensor([1.0, 2.0, 3.0])
e = b.expand(4, 3)
print("\ne.stride():", e.stride(), "| storage 바이트:", e.untyped_storage().nbytes())
try:
    e.add_(1)
except RuntimeError as err:
    print("e.add_(1) ->", str(err).splitlines()[0])
b[0] = 100.0
print("b[0]=100 뒤 e[:, 0]:", e[:, 0].tolist())
```

```text
e.stride(): (0, 1) | storage 바이트: 12
e.add_(1) -> unsupported operation: more than one element of the written-to tensor refers to a single memory location. Please clone() the tensor before performing the operation.
b[0]=100 뒤 e[:, 0]: [100.0, 100.0, 100.0, 100.0]
```

4×3 텐서인데 storage는 12바이트(float 3개)뿐이다. in-place 연산은 오류로 막히고, 원본 `b[0]`을 고치면 네 행이 모두 바뀐다. 각 행에 따로 쓰고 싶으면 오류 메시지대로 `clone()`이나 `contiguous()`로 실제 메모리를 만든 뒤 써야 한다.

원본을 보호하려면 view를 읽기만 할지 고칠지에 따라 다르게 다룬다.

- 읽기만 할 텐서: view 그대로 둔다. 복사 비용이 없다.
- 고칠 텐서: `clone()`으로 메모리를 분리한다. `contiguous()`는 이미 contiguous인 텐서에서는 자기 자신을 돌려주므로 분리 수단으로 쓸 수 없다(7장에서 이 차이가 파일 크기로 드러난다).

## 5. view와 reshape: 복사 여부를 data_ptr로 확인하기

`view`는 항상 storage를 공유하는 결과만 만든다. 새 모양을 현재 stride로 표현할 수 없으면 오류를 낸다. `reshape`는 가능하면 view를 만들고, 불가능하면 복사한다. 설치된 `torch/_refs/__init__.py`의 `_reshape_view_helper`가 `allow_copy` 인자 하나로 두 동작을 나눈다(`reshape`는 `allow_copy=True`, `view`는 `False`).

```python
# e4_view_reshape.py
import torch

x = torch.arange(12.).reshape(3, 4)
t = x.t()
print("t.stride():", t.stride(), "| contiguous:", t.is_contiguous())
try:
    t.view(12)
except RuntimeError as err:
    print("t.view(12) ->", str(err).splitlines()[0][:120])
r1 = x.reshape(4, 3)
r2 = t.reshape(12)
print("x.reshape(4,3) 같은 주소:", r1.data_ptr() == x.data_ptr())
print("t.reshape(12)  같은 주소:", r2.data_ptr() == x.data_ptr())
r2[0] = -1
print("r2[0]=-1 뒤 x[0,0]:", x[0, 0].item())

# 비연속이어도 view가 되는 경우: 합치려는 차원끼리 연속이면 된다
y = torch.arange(24.).reshape(2, 3, 4)[:, :, :2]   # 마지막 차원만 자름
print("\ny.shape/stride:", tuple(y.shape), y.stride(), "| contiguous:", y.is_contiguous())
print("y.view(6, 2).stride():", y.view(6, 2).stride())
try:
    y.view(2, 6)
except RuntimeError as err:
    print("y.view(2, 6) ->", str(err).splitlines()[0][:60], "...")
```

```text
t.stride(): (1, 4) | contiguous: False
t.view(12) -> view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subs
x.reshape(4,3) 같은 주소: True
t.reshape(12)  같은 주소: False
r2[0]=-1 뒤 x[0,0]: 0.0

y.shape/stride: (2, 3, 2) (12, 4, 1) | contiguous: False
y.view(6, 2).stride(): (4, 1)
y.view(2, 6) -> view size is not compatible with input tensor's size and str ...
```

결과를 해석하면 다음과 같다.

- `x.reshape(4, 3)`은 `x`가 contiguous이므로 view이다. 주소가 같다.
- `t.reshape(12)`는 복사본이다. 전치된 원소를 한 줄로 펴려면 storage 순서(0, 1, 2, …)가 아니라 (0, 4, 8, 1, …) 순서가 필요하다. 이 순서는 하나의 stride로 표현할 수 없다. 그래서 `r2`를 고쳐도 `x`는 그대로이다.
- `y`는 contiguous가 아닌데도 `view(6, 2)`가 된다. 앞 두 차원 (2, 3)은 stride가 (12, 4)라서 하나로 합쳐도 stride 4로 표현된다. 반면 `view(2, 6)`은 뒤 두 차원 (3, 2)를 합치는데, 마지막 차원을 잘라 낸 탓에 3과 2 사이에 빈칸이 있어 실패한다.

`view`가 되는 조건은 "contiguous여야 한다"보다 넓다. 합치거나 나누는 차원 묶음 안에서만 stride가 이어지면 된다. [torch.Tensor.view 문서](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html)는 이 조건을 $$\text{stride}[i] = \text{stride}[i+1] \times \text{size}[i+1]$$로 적는다.

`reshape`의 결과가 view인지 복사본인지는 입력의 stride에 달려 있다. [torch.reshape 문서](https://docs.pytorch.org/docs/stable/generated/torch.reshape.html)도 복사 여부에 의존하는 코드를 쓰지 말라고 한다. 결과를 고칠 생각이면 `reshape` 뒤에 `clone()`을 붙이고, 공유를 원하면 `view`를 써서 실패를 오류로 받는 편이 안전하다. 오류를 `contiguous()`로 고치는 방법과 그 성능 비용은 [contiguous()와 channels_last]({% post_url 2025-04-01-pytorch-contiguous-channels-last %})에서 다룬다.

## 6. as_strided: 직접 stride를 지정하기와 그 위험

`torch.as_strided(input, size, stride, storage_offset)`는 지금까지 본 모든 view 연산의 바탕이다. 원하는 (size, stride, offset)을 직접 넣어 같은 storage를 임의의 방법으로 읽는다. 1차원 신호에서 길이 3짜리 슬라이딩 윈도를 복사 없이 만들어 본다.

```python
# e5_as_strided.py (앞부분)
import torch

sig = torch.arange(8.)
k, step = 3, 1
n = (sig.numel() - k) // step + 1
win = sig.as_strided(size=(n, k), stride=(step, 1))
print("windows:\n", win)
print("stride:", win.stride(), "| 같은 storage:", win.data_ptr() == sig.data_ptr())
print("unfold와 같은가:", torch.equal(win, sig.unfold(0, k, step)), "| unfold stride:", sig.unfold(0, k, step).stride())
```

```text
windows:
 tensor([[0., 1., 2.],
        [1., 2., 3.],
        [2., 3., 4.],
        [3., 4., 5.],
        [4., 5., 6.],
        [5., 6., 7.]])
stride: (1, 1) | 같은 storage: True
unfold와 같은가: True | unfold stride: (1, 1)
```

6×3 = 18원소짜리 텐서가 원소 8개의 storage 위에 만들어진다. `unfold(0, 3, 1)`과 결과도 stride도 같다. 3장에서 본 대로 `unfold`가 내부에서 `as_strided`를 부르기 때문이다. 이동 평균은 `win.mean(1)` 한 줄로 끝나고 창을 복사해 쌓는 방식보다 메모리를 덜 쓴다.

### 6.1 겹치는 view에 쓰면 검사를 빠져나간다

문제는 쓰기이다. 4장에서 `expand` 텐서의 `add_`는 오류로 막혔다. 슬라이딩 윈도에서도 그럴지 확인한다.

```python
# e5_as_strided.py (가운데)
# 내부 겹침 판정: 0=No, 1=Yes, 2=TooHard
ov = torch._debug_has_internal_overlap
print("\n겹침 판정 sig / expand / win:", ov(sig), ov(sig[:1].expand(3)), ov(win))

# stride 0(expand)은 막히지만 sliding window는 그대로 통과한다
win.add_(1)
print("win.add_(1) 뒤 sig:", sig.tolist())

# 겹치는 칸에 서로 다른 값을 쓰면 마지막에 쓴 값이 남는다
a = torch.zeros(6)
w = a.as_strided((5, 2), (1, 1))
w.copy_(torch.arange(10.).view(5, 2))
print("w.copy_(arange(10)) 뒤 a:", a.tolist())
```

```text
겹침 판정 sig / expand / win: 0 1 2
win.add_(1) 뒤 sig: [1.0, 3.0, 5.0, 6.0, 7.0, 8.0, 8.0, 8.0]
w.copy_(arange(10)) 뒤 a: [0.0, 2.0, 4.0, 6.0, 8.0, 9.0]
```

`win.add_(1)`은 오류 없이 실행된다. 결과는 "각 원소에 1을 더한다"와 다르다. 원소마다 자기를 포함하는 창의 개수만큼 더해졌다. `sig[2]`는 창 3개에 들어 있으므로 2 + 3 = 5가 되었고, 양 끝 원소는 창 1개에만 들어 있어 1만 늘었다.

`copy_`는 더 나쁘다. `a[1]`에는 `w[0, 1] = 1`과 `w[1, 0] = 2`가 모두 쓰이고, 결과에는 2가 남았다. 어느 값이 남는지는 커널이 원소를 쓰는 순서에 달려 있다. 이 순서는 문서가 보장하지 않으며 멀티스레드 CPU 커널이나 GPU에서는 실행마다 달라질 수 있다(이 실험은 1회 실행 결과이다).

검사를 빠져나가는 이유는 겹침 판정 함수의 반환값에 있다. `ATen/MemoryOverlap.h`의 `MemOverlap`은 `No`, `Yes`, `TooHard` 세 값이다. 헤더 주석은 `TooHard`를 "겹칠 수도 있지만 계산 비용이 너무 크다"라고 설명한다. 위 출력에서 `expand`는 1(`Yes`)로 판정되어 막혔고, 슬라이딩 윈도는 2(`TooHard`)로 판정되었다. in-place 연산은 `Yes`일 때만 오류를 낸다. 즉 stride 0 같은 명백한 경우만 잡고, 일반적인 겹침은 검사하지 않는다.

[torch.as_strided 문서](https://docs.pytorch.org/docs/stable/generated/torch.as_strided.html)도 같은 내용을 경고한다. 겹치는 view에 in-place 연산을 하면 동작이 정의되지 않으며 오류가 나지 않을 수도 있다고 적는다. 슬라이딩 윈도에서 값을 고쳐야 한다면 창을 `clone()`한 뒤 고치거나, 창이 아닌 원본 신호를 수정한다.

### 6.2 그 밖의 검사

```python
# e5_as_strided.py (뒷부분)
# 범위 밖 stride: 경계 검사
try:
    sig.as_strided((4, 4), (4, 1))
except RuntimeError as err:
    print("\nas_strided((4,4),(4,1)) ->", str(err).splitlines()[0][:150])

# 서로 다른 두 view가 부분적으로 겹치는 경우는 막힌다
x = torch.ones(6)
try:
    x[1:] += x[:-1]
except RuntimeError as err:
    print("x[1:] += x[:-1] ->", str(err).splitlines()[0][:110])
x[1:] += x[:-1].clone()
print("clone 뒤:", x.tolist())
```

```text
as_strided((4,4),(4,1)) -> setStorage: sizes [4, 4], strides [4, 1], storage offset 0, and itemsize 4 requiring a storage size of 64 are out of bounds for storage of size 32
x[1:] += x[:-1] -> unsupported operation: some elements of the input tensor and the written-to tensor refer to a single memory lo
clone 뒤: [1.0, 2.0, 2.0, 2.0, 2.0, 2.0]
```

storage 범위를 넘는 view는 만들 때 막힌다. 필요한 크기(64바이트)가 storage(32바이트)보다 크다는 메시지이다. 입력과 출력이 부분적으로 겹치는 경우(`x[1:] += x[:-1]`)도 `assert_no_partial_overlap` 계열 검사가 막는다. 검사가 빠지는 것은 출력 텐서 하나의 내부 겹침이 `TooHard`로 판정되는 경우이다.

## 7. storage 공유가 torch.save에 미치는 영향

storage 공유는 저장할 때도 드러난다. 4 MB 텐서에서 10행만 잘라 저장한다.

```python
# e6_save.py
import os, torch

big = torch.randn(1000, 1000)   # 4 MB
head = big[:10]                 # 10행 view
for name, obj in [("big", big), ("head(view)", head), ("head.clone()", head.clone()),
                  ("head.contiguous()", head.contiguous())]:
    path = f"tmp_{name.split('(')[0].replace('.', '_')}.pt"
    torch.save(obj, path)
    print(f"{name:<18} numel={obj.numel():>8}  파일={os.path.getsize(path)/1e6:7.3f} MB")
    os.remove(path)

# 두 view를 같이 저장하면 storage는 한 번만
torch.save({"a": big[:10], "b": big[-10:]}, "tmp_two.pt")
print(f"{'{a,b} 두 view':<18} numel={20000:>8}  파일={os.path.getsize('tmp_two.pt')/1e6:7.3f} MB")
loaded = torch.load("tmp_two.pt")
print("불러온 뒤에도 공유:", loaded["a"].untyped_storage().data_ptr() == loaded["b"].untyped_storage().data_ptr(),
      "| b offset:", loaded["b"].storage_offset())
os.remove("tmp_two.pt")
```

```text
big                numel= 1000000  파일=  4.002 MB
head(view)         numel=   10000  파일=  4.002 MB
head.clone()       numel=   10000  파일=  0.042 MB
head.contiguous()  numel=   10000  파일=  4.002 MB
{a,b} 두 view       numel=   20000  파일=  4.002 MB
불러온 뒤에도 공유: True | b offset: 990000
```

원소 1만 개짜리 `head`를 저장한 파일이 원소 100만 개짜리 `big`과 같은 4.002 MB이다. `clone()`으로 분리해야 0.042 MB가 된다. `head.contiguous()`는 여전히 4 MB이다. 앞 10행은 원래 contiguous이므로 `contiguous()`가 복사 없이 자기 자신을 돌려주기 때문이다.

원인은 `torch/serialization.py`의 `_save`에 있다. 피클러의 `persistent_id`는 텐서를 직렬화할 때 텐서 자체가 아니라 그 storage를 키로 등록한다. 마지막에는 등록된 storage마다 `storage.nbytes()` 바이트 전체를 zip 파일의 `data/<key>` 레코드로 쓴다. 텐서 쪽에는 storage 키와 (offset, size, stride)만 피클로 남는다. 그래서 storage의 어느 부분을 쓰는지와 상관없이 storage 전체가 저장된다.

같은 storage를 공유하는 텐서 여러 개를 함께 저장하면 storage는 한 번만 쓰인다(마지막 두 줄). 불러온 뒤에도 두 텐서는 같은 storage를 공유하고, `b`는 offset 990000에서 시작한다. 이 동작은 공유 관계를 보존한다는 장점이 있다. 반대로 임베딩 행렬 일부나 배치에서 뽑은 샘플 몇 개처럼, 큰 텐서의 일부만 체크포인트나 캐시로 남기려는 경우에는 파일이 예상보다 커진다. [Saving and loading tensors preserves views](https://docs.pytorch.org/docs/stable/notes/serialization.html#saving-and-loading-tensors-preserves-views) 문서 절이 같은 동작과 `clone()` 해결법을 설명한다.

## 8. 측정: view는 크기와 무관하고 복사는 크기에 따라 늘어난다

view 연산이 정말 메타데이터만 바꾸는지 시간으로 확인한다. 정사각 FP32 행렬 세 크기에서 view 연산 셋과 복사 연산 둘을 잰다.

```python
# e7_timing.py
import torch
from torch.utils.benchmark import Timer

torch.set_num_threads(1)
rows = []
for dev in ["cpu", "cuda"]:
    for n in [2**10, 2**16, 2**22]:   # 정사각 행렬 한 변 = sqrt(n)
        side = int(n ** 0.5)
        x = torch.randn(side, side, device=dev)
        res = {}
        for name, stmt in [("transpose", "x.t()"), ("slice", "x[:, ::2]"),
                           ("expand", "x[:1].expand(side, side)"),
                           ("t().contiguous()", "x.t().contiguous()"),
                           ("clone()", "x.clone()")]:
            sync = "torch.cuda.synchronize()" if dev == "cuda" else ""
            t = Timer(stmt=f"{stmt}; {sync}", globals={"x": x, "side": side, "torch": torch})
            m = t.blocked_autorange(min_run_time=0.3)
            res[name] = m.median * 1e6
        rows.append((dev, side, res))
        print(dev, f"{side}x{side}", " | ".join(f"{k}={v:.2f}us" for k, v in res.items()), flush=True)
```

```text
cpu 32x32 transpose=1.63us | slice=2.50us | expand=4.18us | t().contiguous()=6.06us | clone()=2.68us
cpu 256x256 transpose=1.58us | slice=3.00us | expand=3.23us | t().contiguous()=62.94us | clone()=9.12us
cpu 2048x2048 transpose=1.57us | slice=3.03us | expand=3.89us | t().contiguous()=6444.56us | clone()=1162.86us
cuda 32x32 transpose=6.51us | slice=8.62us | expand=9.40us | t().contiguous()=44.94us | clone()=45.12us
cuda 256x256 transpose=5.86us | slice=8.71us | expand=11.79us | t().contiguous()=75.66us | clone()=45.20us
cuda 2048x2048 transpose=6.09us | slice=9.85us | expand=12.04us | t().contiguous()=240.41us | clone()=136.06us
```

측정 조건은 다음과 같다. `torch.utils.benchmark.Timer`의 `blocked_autorange(min_run_time=0.3)`으로 0.3초 이상 반복하고 중앙값을 적었다. CPU는 `torch.set_num_threads(1)`로 1스레드, CUDA는 RTX 3060에서 매 호출 뒤 `torch.cuda.synchronize()`를 포함했다. 다른 GPU 작업과 겹치지 않게 실행했다. `expand` 항목은 `x[:1]` 슬라이싱 시간도 포함한다.

| 연산 | CPU 32² | CPU 256² | CPU 2048² | CUDA 32² | CUDA 256² | CUDA 2048² |
|---|---|---|---|---|---|---|
| `x.t()` | **1.63 µs** | **1.58 µs** | **1.57 µs** | **6.51 µs** | **5.86 µs** | **6.09 µs** |
| `x[:, ::2]` | 2.50 µs | 3.00 µs | 3.03 µs | 8.62 µs | 8.71 µs | 9.85 µs |
| `x[:1].expand(n, n)` | 4.18 µs | 3.23 µs | 3.89 µs | 9.40 µs | 11.79 µs | 12.04 µs |
| `x.t().contiguous()` | 6.06 µs | 62.94 µs | 6444.56 µs | 44.94 µs | 75.66 µs | 240.41 µs |
| `x.clone()` | 2.68 µs | 9.12 µs | 1162.86 µs | 45.12 µs | 45.20 µs | 136.06 µs |

![view 연산과 복사 연산의 시간 비교](/assets/img/posts/pytorch-tensor-stride-storage/view-vs-copy-timing.webp)
_그림 3. view 연산(파랑·주황·초록)은 행렬이 4096배 커져도 시간이 거의 같고, 복사 연산(빨강·보라)은 크기에 따라 늘어난다. 세로축은 로그 눈금이다. (출처: 직접 작성)_

view 연산 세 개는 원소가 1,024개에서 4,194,304개로 4096배 늘어도 CPU에서 1.6~4.2 µs 안에 머문다. 이 시간은 파이썬 호출과 새 `TensorImpl` 객체를 만드는 비용이다. CUDA 쪽도 6~12 µs로 크기와 무관하다. view 연산은 GPU 커널을 띄우지 않으므로, 이 값의 대부분은 함께 잰 `synchronize()` 호출 비용으로 보인다.

복사 시간은 크기에 따라 늘어난다. 2048² 행렬에서 CPU `clone()`은 1.16 ms, `t().contiguous()`는 6.44 ms이다. 같은 양을 복사하는데도 전치 복사가 5.5배 느린 이유는 메모리 접근 순서에 있다. `clone()`은 storage를 앞에서부터 순서대로 읽지만, 전치된 텐서를 contiguous로 만들려면 stride 2048(8 KB 간격)로 건너뛰며 읽어야 해서 캐시를 잘 쓰지 못한다. 이 비용은 [다음 글]({% post_url 2025-04-01-pytorch-contiguous-channels-last %})에서 요소별 연산·행렬곱으로 넓혀 측정한다. GPU에서는 같은 비율이 1.8배(240 µs 대 136 µs)로 줄었다.

## 9. 함정과 체크리스트

- view를 고치면 원본이 바뀐다. 슬라이스나 `t()`로 꺼낸 텐서를 수정할 생각이면 먼저 `clone()`한다.
- `contiguous()`는 메모리 분리 수단이 아니다. 이미 contiguous인 텐서에서는 자기 자신을 돌려준다.
- `reshape`의 결과가 view인지 복사본인지 가정하지 않는다. 공유가 필요하면 `view`, 분리가 필요하면 `clone()`을 명시한다. 확인은 `a.data_ptr() == b.data_ptr()`나 `a.untyped_storage().data_ptr()` 비교로 한다.
- `expand`, `unfold`, `as_strided`로 만든 텐서는 원소가 메모리를 공유한다. in-place 연산을 하지 않는다. `expand`는 오류로 막히지만 겹치는 `as_strided`·`unfold`는 막히지 않고 틀린 값을 쓴다.
- `as_strided`의 stride와 `storage_offset`은 원소 단위(바이트가 아님)이다. stride는 입력 텐서의 stride와 무관하게 storage 기준으로 해석된다. `storage_offset`을 생략하면 입력 텐서의 offset을 그대로 쓰고, 값을 넣으면 storage 처음 기준이다.
- 큰 텐서의 일부를 `torch.save`할 때는 `clone()`한다. 파일 크기가 storage 크기만큼 커진다. 모델 `state_dict` 안에서 다른 텐서의 view인 파라미터(가중치 공유)를 저장할 때는 반대로 이 동작이 공유 관계를 유지해 준다.
- view는 원본 storage를 살려 둔다. 큰 텐서에서 작은 view 하나만 남겨 두어도 storage 전체가 해제되지 않는다. 메모리 해제 순서는 [파이썬 메모리 관리]({% post_url 2025-03-09-python-memory-management-gc %})에서 다룬다.

## 10. 정리

PyTorch 텐서는 storage 하나와 그것을 읽는 방법(offset, size, stride)으로 이루어진다. transpose·permute는 stride 순서를, 슬라이싱은 offset과 stride 배수를, `expand`는 stride 0을, `unfold`와 `as_strided`는 겹치는 stride를 만든다. 이 연산들은 메타데이터만 바꾸므로 크기와 무관하게 수 µs에 끝난다(RTX 3060·CPU 1스레드 측정). 대가로 view와 원본은 수정이 서로 전파되고, 겹치는 view에 쓰면 검사 없이 틀린 값이 남을 수 있으며, `torch.save`는 view가 아니라 storage 전체를 저장한다.

다음 글 [contiguous()와 channels_last]({% post_url 2025-04-01-pytorch-contiguous-channels-last %})는 stride가 연속이 아닐 때 생기는 `view` 오류와 성능 비용, 그리고 같은 shape에 다른 stride를 주는 메모리 포맷(NCHW와 NHWC)을 다룬다.

## 참고 자료

- PyTorch 문서, [Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html)
- PyTorch 문서, [torch.Tensor.view](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html), [torch.reshape](https://docs.pytorch.org/docs/stable/generated/torch.reshape.html), [torch.as_strided](https://docs.pytorch.org/docs/stable/generated/torch.as_strided.html), [torch.Tensor.expand](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.expand.html)
- PyTorch 문서, [torch.Storage](https://docs.pytorch.org/docs/stable/storage.html)
- PyTorch 문서, [Serialization semantics: Saving and loading tensors preserves views](https://docs.pytorch.org/docs/stable/notes/serialization.html#saving-and-loading-tensors-preserves-views)
- PyTorch 소스, [c10/core/TensorImpl.h](https://github.com/pytorch/pytorch/blob/main/c10/core/TensorImpl.h): `storage_`, `storage_offset_`, `sizes_and_strides_`
- PyTorch 소스, [aten/src/ATen/MemoryOverlap.h](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/MemoryOverlap.h), [MemoryOverlap.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/MemoryOverlap.cpp): `has_internal_overlap`, `MemOverlap::TooHard`
- PyTorch 소스, [torch/_refs/\_\_init\_\_.py](https://github.com/pytorch/pytorch/blob/main/torch/_refs/__init__.py): `expand`, `unfold`, `_reshape_view_helper`
- PyTorch 소스, [torch/serialization.py](https://github.com/pytorch/pytorch/blob/main/torch/serialization.py): `_save`의 `persistent_id`
- Edward Z. Yang, [PyTorch internals](https://blog.ezyang.com/2019/05/pytorch-internals/) (2019): 텐서·storage·stride 구조 설명
