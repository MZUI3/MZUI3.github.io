---
title: "[Python] 디스크립터와 __getattr__·__setattr__: nn.Module이 파라미터를 등록하는 방법"
date: 2025-03-13 22:43:00 +0900
last_modified_at: 2026-03-28 16:24:00 +0900
categories: [Python, Internals]
tags: [python, pytorch, descriptor, getattr, setattr, nn-module, parameter, python-internals]
description: "self.w = nn.Parameter(...)는 parameters()에 잡히고 list에 넣은 Linear는 빠지는 이유를 파이썬 속성 조회 순서와 nn.Module.__setattr__·__getattr__ 소스로 설명한다. 대입 함정 8가지를 재현하고 50줄짜리 MiniModule로 등록 방식을 다시 만든다."
---

> - **먼저 읽을 글**: [파이썬 메모리 관리와 GC]({% post_url 2025-03-09-python-memory-management-gc %})
> - **다루는 API**: `object.__getattribute__`, `__getattr__`, `__setattr__`, `property`, `nn.Module.register_parameter`, `register_buffer`, `nn.ModuleList`, `torch.nn.utils.parametrize`
{: .prompt-tip }

> 블록 세 개를 `self.blocks = [Block() for _ in range(3)]`로 만들고 학습을 돌렸다. loss가 거의 줄지 않았고, `sum(p.numel() for p in model.parameters())`를 찍어 보니 블록의 파라미터가 하나도 없었다. 같은 블록을 `self.block0 = Block()`처럼 하나씩 대입하면 잘 잡힌다. 대입하는 방식에 따라 옵티마이저에 넘어가는 파라미터 목록이 달라진다.

이 글은 그 차이가 어디서 생기는지를 파이썬 속성 접근 규칙부터 따라간다. 파이썬이 `obj.name`을 찾는 순서와 디스크립터(descriptor)를 먼저 정리한다. 그다음 `torch/nn/modules/module.py`의 `__setattr__`·`__getattr__`를 읽고, 그 동작이 만드는 함정을 하나씩 재현한다. 마지막에 같은 방식을 50줄 남짓으로 직접 구현해 확인한다.

## 1. 문제 재현

`nn.Parameter`를 속성으로 대입한 모듈과, `nn.Linear` 세 개를 일반 `list`와 `nn.ModuleList`에 각각 넣은 모듈을 비교한다.

```python
import torch
import torch.nn as nn

class WithList(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(4, 4))           # 속성 대입
        self.blocks = [nn.Linear(4, 4) for _ in range(3)]  # 일반 list

class WithModuleList(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(4, 4))
        self.blocks = nn.ModuleList(nn.Linear(4, 4) for _ in range(3))

for cls in (WithList, WithModuleList):
    m = cls()
    names = [n for n, _ in m.named_parameters()]
    print(f"{cls.__name__:15s} 파라미터 {len(names)}개: {names}")

m = WithList()
print("'w' in m.__dict__      :", "w" in m.__dict__)
print("'blocks' in m.__dict__ :", "blocks" in m.__dict__)
print("m._parameters keys     :", list(m._parameters))
print("m.w is m._parameters['w']:", m.w is m._parameters["w"])
```

```text
WithList        파라미터 1개: ['w']
WithModuleList  파라미터 7개: ['w', 'blocks.0.weight', 'blocks.0.bias', 'blocks.1.weight', 'blocks.1.bias', 'blocks.2.weight', 'blocks.2.bias']
'w' in m.__dict__      : False
'blocks' in m.__dict__ : True
m._parameters keys     : ['w']
m.w is m._parameters['w']: True
```

출력에서 확인되는 것은 다음과 같다.

- `list`에 넣은 `Linear` 세 개의 파라미터 6개가 `named_parameters()`에서 빠졌다.
- `self.w`로 대입한 파라미터는 인스턴스 `__dict__`에 없다. 대신 `m._parameters`라는 dict에 들어 있다.
- 그런데도 `m.w`는 정상으로 읽히고, 읽은 값은 `_parameters["w"]`와 같은 객체이다.

대입한 값은 `__dict__`가 아닌 다른 곳에 저장됐고, 조회할 때는 그곳에서 값을 찾아왔다. 이 두 동작은 파이썬이 열어 둔 두 훅, `__setattr__`과 `__getattr__`로 구현되어 있다. 훅이 언제 불리는지 알려면 파이썬의 기본 속성 조회 순서를 먼저 알아야 한다.

## 2. 속성 조회 순서와 디스크립터

### 2.1 디스크립터의 정의

디스크립터는 `__get__`, `__set__`, `__delete__` 가운데 하나 이상을 정의한 객체이다. 디스크립터가 클래스 속성으로 놓여 있으면, 인스턴스에서 그 이름을 읽거나 쓸 때 파이썬이 해당 메서드를 대신 호출한다. 파이썬 공식 문서(Descriptor HowTo Guide)는 이를 두 종류로 나눈다.

- **데이터 디스크립터**(data descriptor): `__set__` 또는 `__delete__`가 있다. 예: `property`.
- **비데이터 디스크립터**(non-data descriptor): `__get__`만 있다. 예: 함수, `classmethod`, `staticmethod`.

두 종류는 인스턴스 `__dict__`와 견준 우선순위가 다르다. CPython의 `object.__getattribute__`(C 구현은 `Objects/object.c`의 `_PyObject_GenericGetAttrWithDict`)는 다음 순서로 찾는다.

1. `type(obj).__mro__`를 따라 클래스 속성을 찾는다. 찾은 값이 데이터 디스크립터이면 `__get__`을 호출해 바로 반환한다.
2. `obj.__dict__`에 이름이 있으면 그 값을 반환한다.
3. 1단계에서 찾은 클래스 속성이 있으면, `__get__`이 있을 때 호출하고 없으면 값 그대로 반환한다.
4. 여기까지 실패하면 `AttributeError`이다. 클래스에 `__getattr__`이 정의되어 있으면 이때 호출된다.

![obj.name 조회 순서](/assets/img/posts/python-descriptors-nn-module/attribute-lookup-order.webp)
_그림 1. 파이썬의 기본 속성 조회 순서이다. 데이터 디스크립터가 인스턴스 dict보다 먼저이고, `__getattr__`은 마지막에 한 번 불린다. (출처: 파이썬 Descriptor HowTo Guide를 바탕으로 다시 그림)_

### 2.2 순서를 직접 확인하기

세 이름 `a`, `b`, `c`에 각각 데이터 디스크립터, 비데이터 디스크립터, 일반 값을 클래스 속성으로 두고, 인스턴스 `__dict__`에도 같은 이름을 억지로 넣는다.

```python
# 속성 조회 순서 실험: 데이터 디스크립터 > 인스턴스 dict > 비데이터 디스크립터 > __getattr__
class DataDesc:
    def __get__(self, obj, objtype=None):
        return "데이터 디스크립터"
    def __set__(self, obj, value):
        print(f"  DataDesc.__set__({value!r}) 호출, __dict__에 쓰지 않음")

class NonDataDesc:
    def __get__(self, obj, objtype=None):
        return "비데이터 디스크립터"

class C:
    a = DataDesc()
    b = NonDataDesc()
    c = "클래스 속성"
    def __getattr__(self, name):
        return f"__getattr__({name!r})"

obj = C()
# 인스턴스 dict에 같은 이름을 강제로 넣는다(__setattr__을 거치지 않음)
obj.__dict__.update(a="인스턴스 dict", b="인스턴스 dict", c="인스턴스 dict")
for name in "abcz":
    print(f"obj.{name} -> {getattr(obj, name)}")

print("obj.a = 1 대입:")
obj.a = 1
print("obj.__dict__['a'] :", obj.__dict__["a"])
```

```text
obj.a -> 데이터 디스크립터
obj.b -> 인스턴스 dict
obj.c -> 인스턴스 dict
obj.z -> __getattr__('z')
obj.a = 1 대입:
  DataDesc.__set__(1) 호출, __dict__에 쓰지 않음
obj.__dict__['a'] : 인스턴스 dict
```

`a`는 인스턴스 dict에 값이 있어도 데이터 디스크립터가 이긴다. `b`와 `c`는 인스턴스 dict가 이긴다. 어디에도 없는 `z`만 `__getattr__`까지 내려간다. 대입도 같은 규칙을 따른다. `obj.a = 1`은 `DataDesc.__set__`이 가로채고 `__dict__`는 그대로 남는다.

### 2.3 메서드와 property도 디스크립터이다

평소 쓰는 함수, `property`, `classmethod`, `staticmethod`가 모두 디스크립터이다.

```python
# 함수·property·classmethod·staticmethod는 모두 디스크립터이다
class D:
    def f(self): pass
    @property
    def p(self): return 1
    @classmethod
    def cm(cls): pass
    @staticmethod
    def sm(): pass

for name in ("f", "p", "cm", "sm"):
    attr = D.__dict__[name]
    print(f"{name:2s} {type(attr).__name__:12s} __get__={hasattr(attr, '__get__')!s:5s} "
          f"__set__={hasattr(attr, '__set__')!s:5s}")

d = D()
print("D.__dict__['f'].__get__(d, D) :", D.__dict__["f"].__get__(d, D))
print("d.f                           :", d.f)
```

```text
f  function     __get__=True  __set__=False
p  property     __get__=True  __set__=True 
cm classmethod  __get__=True  __set__=False
sm staticmethod __get__=True  __set__=False
D.__dict__['f'].__get__(d, D) : <bound method D.f of <__main__.D object at 0x0000025662CCCA40>>
d.f                           : <bound method D.f of <__main__.D object at 0x0000025662CCCA40>>
```

`d.f`가 바운드 메서드가 되는 이유는 함수 객체의 `__get__`이 인스턴스를 첫 인자로 묶은 메서드 객체를 돌려주기 때문이다. 함수는 비데이터 디스크립터라서 `d.__dict__["f"] = ...`로 인스턴스 단위로 덮어쓸 수 있다. `property`는 setter를 정의하지 않아도 `__set__`을 가진 데이터 디스크립터이다. setter가 없는 property에 대입하면 `AttributeError`가 나는 것도 `__set__`이 그렇게 구현되어 있어서이다.

## 3. `__getattribute__`와 `__getattr__`

이름이 비슷한 두 훅은 불리는 시점이 다르다.

- `__getattribute__`는 모든 `obj.name` 조회에서 불린다. 2장의 1~3단계가 `object.__getattribute__`의 기본 구현이다.
- `__getattr__`은 `__getattribute__`가 `AttributeError`를 냈을 때만 불린다.

```python
# __getattribute__는 모든 조회마다, __getattr__은 일반 조회가 AttributeError로 실패했을 때만 불린다
class Traced:
    cls_attr = 1
    def __init__(self):
        self.inst_attr = 2
    def __getattribute__(self, name):
        if not name.startswith("__"):
            print(f"  __getattribute__({name!r})")
        return super().__getattribute__(name)
    def __getattr__(self, name):
        print(f"  __getattr__({name!r})")
        if name == "virtual":
            return 3
        raise AttributeError(name)

t = Traced()
for name in ("inst_attr", "cls_attr", "virtual", "missing"):
    print(f"t.{name}:")
    try:
        print("  ->", getattr(t, name))
    except AttributeError as e:
        print("  -> AttributeError:", e)
```

```text
t.inst_attr:
  __getattribute__('inst_attr')
  -> 2
t.cls_attr:
  __getattribute__('cls_attr')
  -> 1
t.virtual:
  __getattribute__('virtual')
  __getattr__('virtual')
  -> 3
t.missing:
  __getattribute__('missing')
  __getattr__('missing')
  -> AttributeError: missing
```

`virtual`은 어디에도 저장되지 않은 이름인데 `__getattr__`이 값을 만들어 냈다. `nn.Module`은 `__getattribute__`를 건드리지 않고 `__getattr__`만 정의한다. 일반 속성(`training`, `forward` 같은 메서드)은 기본 경로로 빠르게 찾고, 파라미터·버퍼·서브모듈만 기본 경로가 실패한 뒤 `__getattr__`에서 찾는다.

대입 쪽에는 이런 두 단계 구분이 없다. `obj.name = value`는 항상 `type(obj).__setattr__`을 부른다. 기본 구현 `object.__setattr__`이 데이터 디스크립터의 `__set__`을 먼저 확인하고, 없으면 `__dict__`에 쓴다. `nn.Module`은 이 `__setattr__`을 덮어써서 값의 타입을 보고 저장 위치를 고른다.

## 4. `nn.Module.__setattr__` 소스 읽기

### 4.1 `__init__`이 만드는 저장소

`Module.__init__`(PyTorch 2.11 `torch/nn/modules/module.py`)은 저장소 dict를 먼저 만든다. 다음은 그 일부이다.

```python
# torch/nn/modules/module.py, Module.__init__ (일부 발췌)
super().__setattr__("training", True)
super().__setattr__("_parameters", {})
super().__setattr__("_buffers", {})
super().__setattr__("_non_persistent_buffers_set", set())
...
super().__setattr__("_modules", {})
```

여기서 `self._parameters = {}`가 아닌 `super().__setattr__(...)`을 쓴다. 소스 주석에는 `Module.__setattr__`의 부가 처리 비용을 피하려는 것이라고 적혀 있다. 아직 `_modules`가 없는 상태에서 `Module.__setattr__`을 부르면 그 안의 `self.__dict__.get("_modules")`가 `None`이 되는 문제도 있다. 그래서 하위 클래스에서 `super().__init__()`보다 먼저 서브모듈을 대입하면 오류가 난다(6장).

### 4.2 분기 구조

`__setattr__`의 본문을 줄여서 옮기면 다음과 같다. 훅 호출과 `register_buffer` 호환성 처리는 뺐다.

```python
# torch/nn/modules/module.py, Module.__setattr__ (요약 발췌)
params = self.__dict__.get("_parameters")
if isinstance(value, Parameter):
    remove_from(self.__dict__, self._buffers, self._modules, self._non_persistent_buffers_set)
    self.register_parameter(name, value)
elif params is not None and name in params:
    if value is not None:
        raise TypeError(f"cannot assign '{torch.typename(value)}' as parameter '{name}' ...")
    self.register_parameter(name, value)
else:
    modules = self.__dict__.get("_modules")
    if isinstance(value, Module):
        remove_from(self.__dict__, self._parameters, self._buffers, self._non_persistent_buffers_set)
        modules[name] = value
    elif modules is not None and name in modules:
        if value is not None:
            raise TypeError(...)
        modules[name] = value
    else:
        buffers = self.__dict__.get("_buffers")
        if isinstance(value, Buffer) or buffers is not None and name in buffers:
            ...  # Tensor·None이 아니면 TypeError
            self.register_buffer(name, value, persistent)
        else:
            super().__setattr__(name, value)
```

![nn.Module.__setattr__ 분기](/assets/img/posts/python-descriptors-nn-module/module-setattr-branches.webp)
_그림 2. `nn.Module.__setattr__`은 값의 타입과 이미 등록된 이름을 차례로 확인해 저장 위치를 고른다. 어디에도 해당하지 않으면 `object.__setattr__`으로 `__dict__`에 쓴다. (출처: PyTorch 2.11 소스를 바탕으로 직접 작성)_

분기를 보면 다음을 알 수 있다.

- 판단 기준은 `isinstance`이다. `Parameter`, `Module`, `Buffer` 인스턴스만 등록 대상이다. `list`, `dict`, `tuple`은 안에 무엇이 들었는지 보지 않고 마지막 `else`로 가서 `__dict__`에 들어간다. 1장의 `list`가 빠진 원인이 이것이다.
- 새 값의 타입보다 "이미 등록된 이름인가"를 먼저 보는 분기가 있다. 이미 파라미터인 이름에 일반 텐서를 대입하면 `TypeError`이다.
- 일반 `torch.Tensor`는 버퍼로 등록되지 않는다. `register_buffer`로 등록했거나 `nn.Buffer`로 감싼 값만 버퍼가 된다. `nn.Buffer`는 `torch/nn/parameter.py`에 정의된 Tensor 하위 클래스이다.

### 4.3 값이 실제로 어디에 들어가는지 확인하기

```python
# nn.Module.__setattr__이 값의 타입에 따라 어느 dict로 보내는지 확인한다
import torch
import torch.nn as nn

def where(m, name):
    places = [d for d in ("_parameters", "_buffers", "_modules") if name in getattr(m, d)]
    if name in m.__dict__:
        places.append("__dict__")
    return places or ["(없음)"]

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(2))        # Parameter
        self.fc = nn.Linear(2, 2)                    # Module
        self.register_buffer("mean", torch.zeros(2)) # buffer
        self.stat = nn.Buffer(torch.ones(2))         # nn.Buffer 대입
        self.mask = torch.ones(2)                    # 일반 Tensor
        self.scale = 0.5                             # 파이썬 값
        self.layers = [nn.Linear(2, 2)]              # list

m = Net()
for name in ("w", "fc", "mean", "stat", "mask", "scale", "layers"):
    print(f"{name:6s} -> {where(m, name)}")
print("__dict__의 사용자 속성:", [k for k in m.__dict__ if not k.startswith("_") and k != "training"])
```

```text
w      -> ['_parameters']
fc     -> ['_modules']
mean   -> ['_buffers']
stat   -> ['_buffers']
mask   -> ['__dict__']
scale  -> ['__dict__']
layers -> ['__dict__']
__dict__의 사용자 속성: ['mask', 'scale', 'layers']
```

각 값은 한 곳에만 들어간다. `__setattr__`의 `remove_from`이 다른 저장소에서 같은 이름을 지우기 때문이다.

### 4.4 같은 이름에 다른 종류를 다시 대입하기

처음에는 "같은 이름에 다시 대입하면 새 종류의 저장소로 옮겨진다"고 예상했다. 실제로 돌려 보니 방향에 따라 옮겨지기도 하고 `TypeError`가 나기도 했다. 기존 종류 4가지와 새 값 4가지를 모두 조합했다.

```python
# 같은 이름에 다른 종류의 값을 다시 대입하면 어떻게 되는가: 4x4 행렬
import torch
import torch.nn as nn

def where(m, name):
    for d in ("_parameters", "_buffers", "_modules"):
        if name in getattr(m, d):
            return d[1:]
    return "__dict__" if name in m.__dict__ else "-"

def make(kind):
    m = nn.Module()
    if kind == "parameter":
        m.x = nn.Parameter(torch.zeros(1))
    elif kind == "buffer":
        m.register_buffer("x", torch.zeros(1))
    elif kind == "module":
        m.x = nn.Identity()
    else:
        m.x = 0
    return m

new_values = {
    "Parameter": lambda: nn.Parameter(torch.ones(1)),
    "Tensor": lambda: torch.ones(1),
    "Module": lambda: nn.Identity(),
    "None": lambda: None,
}
print(f"{'기존 \\ 새 값':12s}" + "".join(f"{k:>14s}" for k in new_values))
for kind in ("parameter", "buffer", "module", "plain"):
    row = []
    for vname, v in new_values.items():
        m = make(kind)
        try:
            m.x = v()
            row.append(where(m, "x"))
        except TypeError:
            row.append("TypeError")
    print(f"{kind:12s}" + "".join(f"{r:>14s}" for r in row))
```

```text
기존 \ 새 값         Parameter        Tensor        Module          None
parameter       parameters     TypeError     TypeError    parameters
buffer          parameters       buffers       modules       buffers
module          parameters     TypeError       modules       modules
plain           parameters      __dict__       modules      __dict__
```

| 기존 \ 새 값 | `Parameter` | `Tensor` | `Module` | `None` |
|---|---|---|---|---|
| 파라미터 | 파라미터 교체 | **TypeError** | **TypeError** | `_parameters`에 `None` |
| 버퍼 | 파라미터로 이동 | 버퍼 값 교체 | 서브모듈로 이동 | `_buffers`에 `None` |
| 서브모듈 | 파라미터로 이동 | **TypeError** | 서브모듈 교체 | `_modules`에 `None` |
| 일반 속성 | 파라미터로 이동 | `__dict__` | 서브모듈로 이동 | `__dict__` |

`Parameter`는 첫 분기에서 처리되므로 어떤 이름이든 파라미터로 옮겨진다. 파라미터 이름에 `Module`을 대입하면 `TypeError`이다. "이미 파라미터인 이름인가"를 보는 두 번째 분기가 `isinstance(value, Module)`보다 앞에 있기 때문이다. 버퍼는 반대로 가장 늦게 확인하므로 `Parameter`와 `Module` 어느 쪽으로도 옮겨진다. 종류를 바꾸고 싶으면 `del m.x`로 먼저 지운 뒤 대입한다. `Module.__delattr__`은 세 저장소에서 이름을 찾아 지운다.

## 5. `nn.Module.__getattr__`: 값이 `__dict__`에 없는 이유

조회는 대입보다 단순하다.

```python
# torch/nn/modules/module.py, Module.__getattr__ (PyTorch 2.11)
def __getattr__(self, name: str) -> Union[Tensor, "Module"]:
    if "_parameters" in self.__dict__:
        _parameters = self.__dict__["_parameters"]
        if name in _parameters:
            return _parameters[name]
    if "_buffers" in self.__dict__:
        _buffers = self.__dict__["_buffers"]
        if name in _buffers:
            return _buffers[name]
    if "_modules" in self.__dict__:
        modules = self.__dict__["_modules"]
        if name in modules:
            return modules[name]
    raise AttributeError(
        f"'{type(self).__name__}' object has no attribute '{name}'"
    )
```

`lin.weight`를 읽으면 다음 순서로 진행된다.

1. `object.__getattribute__`가 `Linear`, `Module`, `object` 클래스 dict에서 `weight`를 찾는다. 없다.
2. `lin.__dict__`에서 찾는다. 없다. `__setattr__`이 `_parameters`로 보냈기 때문이다.
3. `AttributeError`가 나고, 파이썬이 `Module.__getattr__("weight")`를 부른다.
4. `_parameters` → `_buffers` → `_modules` 순서로 찾아 반환한다.

저장 위치를 종류별로 나눠 두었기 때문에 순회도 간단하다. `named_parameters()`는 각 모듈의 `_parameters.items()`만 모으면 되고, `named_modules()`는 `_modules`만 따라 재귀하면 된다. 실제로 `_named_members`는 `named_modules()`로 모듈을 돌면서 `get_members_fn(module)`로 각 dict를 읽고, 이미 본 텐서는 `memo` 집합으로 거른다. 같은 파라미터를 두 모듈이 공유해도(weight tying) 한 번만 나오는 이유가 이 `memo`이다.

`__dict__`에 값이 없어도 `dir(lin)`에 `weight`가 보이는 것은 `Module.__dir__`이 `_parameters`, `_modules`, `_buffers`의 키를 합쳐서 돌려주기 때문이다. IDE 자동 완성이 정상으로 동작하는 것도 이 덕분이다. `hasattr`은 `getattr`을 불러 보는 함수이므로 `__getattr__` 덕분에 정상으로 동작한다.

### 5.1 디스크립터는 `_parameters`보다 먼저이다

`__getattr__`은 조회 순서의 마지막 단계이다. 클래스에 같은 이름의 디스크립터가 있으면 `_parameters`는 보지도 않는다. `torch.nn.utils.parametrize`가 이 순서를 이용한다. `register_parametrization`은 모듈의 클래스를 `Parametrized<원래이름>`이라는 하위 클래스로 바꾸고(`_inject_new_class`), 그 클래스에 같은 이름의 `property`를 심는다(`_inject_property`). 원래 파라미터는 `parametrizations.weight.original`로 옮긴다.

```python
# e05_pitfalls.py의 8번 항목
def p8():
    from torch.nn.utils import parametrize
    class Sym(nn.Module):
        def forward(self, X):
            return X.triu() + X.triu(1).T
    lin = nn.Linear(3, 3)
    print("  전: class =", type(lin).__name__, "| 'weight' in _parameters:", "weight" in lin._parameters)
    parametrize.register_parametrization(lin, "weight", Sym())
    print("  후: class =", type(lin).__name__, "| 'weight' in _parameters:", "weight" in lin._parameters)
    print("  type(lin).__dict__['weight'] :", type(type(lin).__dict__["weight"]).__name__)
    print("  named_parameters:", [n for n, _ in lin.named_parameters()])
    print("  weight 대칭?", torch.equal(lin.weight, lin.weight.T))
```

```text
[parametrize의 property 주입]
  전: class = Linear | 'weight' in _parameters: True
  후: class = ParametrizedLinear | 'weight' in _parameters: False
  type(lin).__dict__['weight'] : property
  named_parameters: ['bias', 'parametrizations.weight.original']
  weight 대칭? True
```

`lin.weight`는 이제 클래스의 `property`(데이터 디스크립터)가 처리한다. 읽을 때마다 `original`에서 대칭 행렬을 계산해 돌려준다. `forward`의 코드(`F.linear(x, self.weight, self.bias)`)는 그대로 둔 채 가중치에 제약을 거는 방법이다. 인스턴스마다 클래스를 바꾸는 이유는 property가 클래스 속성이어야 하기 때문이다. 같은 `nn.Linear`의 다른 인스턴스까지 바뀌면 안 된다.

## 6. 함정과 해결

아래 코드는 모두 `e05_pitfalls.py` 한 파일에서 실행했다. 각 항목은 `run(title, fn)`으로 감싸 예외를 잡고 출력한다. 글에는 항목별 코드와 그 출력만 옮긴다.

### 6.1 일반 `list`·`dict`에 서브모듈 넣기

1장에서 본 함정이다. `list`는 `Module`이 아니므로 `__dict__`에 들어간다. 파라미터가 옵티마이저에 넘어가지 않는 것 말고도 문제가 세 가지 더 있다. `.to("cuda")`가 그 안의 모듈을 옮기지 않는다. `state_dict()`에서 빠진다. `model.train()`·`eval()`이 그 안의 Dropout·BatchNorm 모드를 바꾸지 않는다. `nn.ModuleList`, `nn.ModuleDict`, `nn.ParameterList`, `nn.ParameterDict`를 쓰면 해결된다. 이 컨테이너들은 그 자체가 `Module`이라서 `_modules`에 등록되고, 원소를 `"0"`, `"1"` 같은 문자열 이름으로 자기 `_modules`(또는 `_parameters`)에 넣는다.

### 6.2 이미 등록된 파라미터 이름에 텐서 대입

```python
# 1) 이미 파라미터인 이름에 일반 Tensor 대입
def p1():
    lin = nn.Linear(2, 2)
    lin.weight = lin.weight * 2
run("파라미터 이름에 Tensor 대입", p1)

def p1_fix():
    lin = nn.Linear(2, 2)
    with torch.no_grad():
        lin.weight.mul_(2)                      # 제자리 수정
    lin.weight = nn.Parameter(lin.weight * 2)   # 또는 새 Parameter
    print("  고친 뒤:", type(lin.weight).__name__, lin.weight.requires_grad)
run("고치는 방법", p1_fix)
```

```text
[파라미터 이름에 Tensor 대입]
  TypeError: cannot assign 'torch.FloatTensor' as parameter 'weight' (torch.nn.Parameter or None expected)
[고치는 방법]
  고친 뒤: Parameter True
```

`lin.weight * 2`의 결과는 `Parameter`가 아닌 일반 텐서이다. 4.2절의 두 번째 분기에 걸린다. 값만 바꾸려면 `torch.no_grad()` 안에서 제자리 연산(`mul_`, `copy_`)을 쓴다. 이 방법은 옵티마이저가 들고 있는 파라미터 객체도 그대로 유지한다. 새 `nn.Parameter`로 바꾸면 등록은 되지만 객체가 새로 생긴다. 이미 만든 옵티마이저는 옛 객체를 계속 갱신하므로 옵티마이저를 다시 만들어야 한다. 가중치를 다른 텐서의 함수로 표현하려면 5.1절의 parametrize를 쓴다.

### 6.3 `super().__init__()`보다 먼저 대입

```python
# 2) super().__init__() 전에 대입
class Early(nn.Module):
    def __init__(self):
        self.fc = nn.Linear(2, 2)
        super().__init__()
run("super().__init__() 전에 서브모듈 대입", Early)
```

```text
[super().__init__() 전에 서브모듈 대입]
  AttributeError: cannot assign module before Module.__init__() call
```

`_modules`가 아직 없으므로 `__setattr__`이 명시적으로 막는다. 일반 값(`self.hidden = 64`)은 마지막 `else`로 가서 통과한다. 그래서 일반 값은 되는데 모듈만 안 돼서 헷갈리기 쉽다. `super().__init__()`은 항상 `__init__`의 첫 줄에 둔다.

### 6.4 `register_buffer(persistent=False)`와 일반 텐서 속성

```python
# 3) persistent=False 버퍼는 state_dict에 없다
def p3():
    m = nn.Module()
    m.register_buffer("a", torch.zeros(1))
    m.register_buffer("b", torch.zeros(1), persistent=False)
    m.c = torch.zeros(1)
    print("  buffers   :", [n for n, _ in m.named_buffers()])
    print("  state_dict:", list(m.state_dict()))
run("persistent=False 버퍼", p3)

# 4) 일반 Tensor 속성은 .to()를 따라가지 않는다
def p4():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(2, 2)
            self.register_buffer("buf", torch.ones(2))
            self.plain = torch.ones(2)
    m = M().to("cuda")
    print("  fc.weight:", m.fc.weight.device, "| buf:", m.buf.device, "| plain:", m.plain.device)
run(".to('cuda') 뒤 장치", p4)
```

```text
[persistent=False 버퍼]
  buffers   : ['a', 'b']
  state_dict: ['a']
[.to('cuda') 뒤 장치]
  fc.weight: cuda:0 | buf: cuda:0 | plain: cpu
```

텐서 상태를 모듈에 둘 때 선택지는 세 가지이다.

| 방법 | `named_buffers()` | `state_dict()` | `.to()`·`.half()`를 따라감 | 쓰임 |
|---|---|---|---|---|
| `register_buffer(name, t)` | 포함 | 포함 | 예 | BatchNorm `running_mean`처럼 저장할 상태 |
| `register_buffer(name, t, persistent=False)` | 포함 | 빠짐 | 예 | causal mask, RoPE cos/sin 표처럼 다시 만들 수 있는 캐시 |
| `self.name = t` | 빠짐 | 빠짐 | **아니오** | 피한다 |

`persistent=False`는 `_buffers`에 넣되 `_non_persistent_buffers_set`에 이름을 추가한다. `state_dict()`의 `_save_to_state_dict`가 이 집합에 있는 이름을 건너뛴다. 이렇게 하면 체크포인트 크기가 줄고 마스크 크기가 바뀌어도 옛 체크포인트를 읽을 수 있다. 반대로 학습 중에 갱신되는 상태를 `persistent=False`로 두면 체크포인트를 불러온 뒤 그 상태가 초기값으로 돌아간다. 일반 텐서 속성은 `.to("cuda")` 뒤에도 CPU에 남아 첫 `forward`에서 장치 불일치 오류를 낸다.

### 6.5 property 안의 `AttributeError`가 사라진다

`nn.Module`에 property를 두면 오류 메시지가 엉뚱한 곳을 가리킬 수 있다.

```python
# 5) property 안의 AttributeError가 __getattr__ 오류로 바뀐다
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)
    @property
    def out_dim(self):
        return self.fc.out_feature   # 오타: out_features
run("property 안의 오타", lambda: Head().out_dim)
```

```text
[property 안의 오타]
  AttributeError: 'Head' object has no attribute 'out_dim'
```

실제 오류는 `Linear`에 `out_feature`가 없다는 것이다. 그런데 메시지는 `Head`에 `out_dim`이 없다고 한다. property의 `__get__`이 `AttributeError`를 내면, 파이썬은 그것을 "기본 조회 실패"로 보고 `Module.__getattr__("out_dim")`을 부른다. `__getattr__`은 세 dict에서 `out_dim`을 못 찾고 새 `AttributeError`를 낸다. 원래 예외는 연결되지 않는다.

```python
class HeadFixed(Head):
    @property
    def out_dim(self):
        try:
            return self.fc.out_feature
        except AttributeError as e:
            # AttributeError가 아닌 예외로 바꿔 __getattr__ 폴백을 막는다
            raise RuntimeError("out_dim 계산 실패") from e
```

```text
메시지 : 'Head' object has no attribute 'out_dim'
__context__: None
메시지 : out_dim 계산 실패 | 원인: 'Linear' object has no attribute 'out_feature'
```

첫 두 줄은 원래 `Head`에서 잡은 예외의 메시지와 `__context__`이다(`e05b_property_fix.py`). `__context__`가 `None`이라서 traceback에도 원래 오류가 남지 않는다. property 안에서 `AttributeError`를 다른 예외로 바꾸면 원인이 보인다. 이 문제는 `nn.Module`뿐 아니라 `__getattr__`을 정의한 모든 클래스에서 생긴다. 디버깅할 때는 `type(m).out_dim.fget(m)`처럼 getter를 직접 호출해도 원래 오류를 볼 수 있다.

### 6.6 클래스 속성으로 둔 `Parameter`

```python
# 6) 클래스 속성으로 둔 Parameter는 등록되지 않는다
class ClassLevel(nn.Module):
    w = nn.Parameter(torch.zeros(2))
run("클래스 속성 Parameter", lambda: print("  parameters:", list(ClassLevel().named_parameters())))
```

```text
[클래스 속성 Parameter]
  parameters: []
```

클래스 본문의 대입은 인스턴스의 `__setattr__`을 거치지 않는다. `w`는 `ClassLevel.__dict__`에 들어가고, 모든 인스턴스가 이 텐서 하나를 공유한다. `m.w`는 2장 3단계에서 클래스 속성으로 읽히므로 오류도 나지 않는다. 파라미터는 `__init__`에서 `self.w = ...`로 만든다.

### 6.7 서브모듈을 `None`으로 지우기

```python
# 7) 서브모듈 이름을 None으로 대입하면 _modules에 None으로 남는다
def p7():
    m = nn.Sequential(nn.Linear(2, 2), nn.ReLU())
    m.extra = nn.Linear(2, 2)
    m.extra = None
    print("  _modules :", {k: type(v).__name__ for k, v in m._modules.items()})
    print("  children :", [type(c).__name__ for c in m.children()])
    del m.extra
    print("  del 뒤   :", list(m._modules))
run("서브모듈을 None으로", p7)
```

```text
[서브모듈을 None으로]
  _modules : {'0': 'Linear', '1': 'ReLU', 'extra': 'NoneType'}
  children : ['Linear', 'ReLU']
  del 뒤   : ['0', '1']
```

`None`을 대입하면 이름은 `_modules`에 남는다. `children()`은 `None`을 건너뛰므로 대부분의 동작에는 문제가 없다. 그러나 `nn.Sequential`은 `_modules.values()`를 순서대로 호출하므로 `forward`에서 `None`을 부르다 실패한다. 이름까지 지우려면 `del`을 쓴다. `bias=False`인 `Linear`는 이렇게 `None`이 허용되는 것을 이용해 `self.register_parameter("bias", None)`로 "자리만 있는 파라미터"를 둔다.

## 7. 직접 만들기: MiniModule

지금까지 읽은 동작을 그대로 흉내 내는 클래스를 만든다. 파라미터와 서브모듈 두 종류만 다루고 버퍼와 훅은 뺐다.

```python
# nn.Module의 등록 방식을 50줄로 흉내 낸 MiniModule
import torch

class MiniParameter(torch.Tensor):
    def __new__(cls, data):
        return torch.Tensor._make_subclass(cls, data.detach(), True)

class MiniModule:
    def __init__(self):
        # self._params = {}로 쓰면 아래 __setattr__이 불리므로 object의 것을 직접 부른다
        object.__setattr__(self, "_params", {})
        object.__setattr__(self, "_children", {})

    def __setattr__(self, name, value):
        params = self.__dict__.get("_params")
        if params is None:
            raise AttributeError("MiniModule.__init__()을 먼저 불러야 한다")
        if isinstance(value, MiniParameter):
            self._children.pop(name, None)
            self.__dict__.pop(name, None)
            params[name] = value
        elif isinstance(value, MiniModule):
            params.pop(name, None)
            self.__dict__.pop(name, None)
            self._children[name] = value
        elif name in params:
            raise TypeError(f"'{name}'은 파라미터이다. MiniParameter만 대입할 수 있다")
        else:
            object.__setattr__(self, name, value)

    def __getattr__(self, name):
        # 일반 조회(__dict__, 클래스)가 실패했을 때만 여기로 온다
        d = self.__dict__
        if name in d["_params"]:
            return d["_params"][name]
        if name in d["_children"]:
            return d["_children"][name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __delattr__(self, name):
        for d in (self._params, self._children):
            if name in d:
                del d[name]
                return
        object.__delattr__(self, name)

    def named_parameters(self, prefix=""):
        for name, p in self._params.items():
            yield prefix + name, p
        for name, child in self._children.items():
            yield from child.named_parameters(prefix + name + ".")

    def parameters(self):
        for _, p in self.named_parameters():
            yield p

    def __call__(self, *args):
        return self.forward(*args)
```

`MiniParameter`는 `torch.nn.Parameter.__new__`과 같은 방식으로 `torch.Tensor._make_subclass(cls, data, requires_grad)`를 써서 기존 텐서를 하위 클래스로 감싼다. `__setattr__`의 분기 순서는 `nn.Module`과 같다. 타입 검사가 먼저이고, 이미 파라미터인 이름에 다른 값을 대입하는 경우를 그다음에 막는다. `__getattr__`에서 `self._params` 대신 `self.__dict__["_params"]`를 쓴 것도 `nn.Module`을 따른 것이다. `__init__` 전이나 `copy`·`pickle` 복원 중에는 `_params`가 아직 없다. 그 상태에서 `self._params`를 쓰면 `__getattr__`이 자기 자신을 다시 불러 무한 재귀에 빠진다.

이 클래스로 2층 MLP를 만들고 실제 옵티마이저로 학습한다.

```python
import torch
from mini_module import MiniModule, MiniParameter

class MiniLinear(MiniModule):
    def __init__(self, i, o):
        super().__init__()
        self.weight = MiniParameter(torch.randn(o, i) * 0.1)
        self.bias = MiniParameter(torch.zeros(o))
    def forward(self, x):
        return x @ self.weight.T + self.bias

class MiniMLP(MiniModule):
    def __init__(self):
        super().__init__()
        self.fc1 = MiniLinear(4, 8)
        self.fc2 = MiniLinear(8, 1)
        self.act = torch.relu          # 일반 속성
    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))

torch.manual_seed(0)
net = MiniMLP()
print("named_parameters:", [(n, tuple(p.shape)) for n, p in net.named_parameters()])
print("net.__dict__ keys:", list(net.__dict__))
print("fc1.__dict__ keys:", list(net.fc1.__dict__))

# 실제로 학습되는지: SGD 몇 스텝
x, y = torch.randn(64, 4), torch.randn(64, 1)
opt = torch.optim.SGD(net.parameters(), lr=0.1)
for step in range(51):
    loss = ((net(x) - y) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 25 == 0:
        print(f"step {step:2d} loss {loss.item():.4f}")

try:
    net.fc1.weight = torch.zeros(8, 4)
except TypeError as e:
    print("TypeError:", e)
```

```text
named_parameters: [('fc1.weight', (8, 4)), ('fc1.bias', (8,)), ('fc2.weight', (1, 8)), ('fc2.bias', (1,))]
net.__dict__ keys: ['_params', '_children', 'act']
fc1.__dict__ keys: ['_params', '_children']
step  0 loss 1.3236
step 25 loss 1.1701
step 50 loss 1.0392
TypeError: 'weight'은 파라미터이다. MiniParameter만 대입할 수 있다
```

`named_parameters()`가 `fc1.weight` 같은 점 표기 이름을 재귀로 만들었다. 인스턴스 `__dict__`에는 저장소 두 개와 일반 속성 `act`만 있다. `torch.optim.SGD`는 `Module`을 전혀 모르고 텐서 이터러블만 받는다. 그래서 `MiniModule.parameters()`를 넘겨도 loss가 1.3236에서 1.0392로 줄었다. `nn.Module`이 하는 일 가운데 파라미터 등록 부분은 이 두 훅과 재귀 이터레이터로 모두 설명된다. 실제 `nn.Module`은 여기에 버퍼, 훅, `state_dict`, `_apply`(`.to()`·`.half()`가 쓰는 재귀 변환)를 더한다.

## 8. 측정: 속성 접근 비용

`lin.weight`는 기본 조회가 한 번 실패한 뒤 파이썬으로 짠 `__getattr__`을 거친다. 대입은 매번 파이썬으로 짠 `__setattr__`을 거친다. 이 비용이 얼마인지 `timeit`으로 쟀다.

```python
# 속성 조회·대입 비용 측정(CPU, 파이썬 수준). 잠금 모드로 실행한다. (import 줄임)
class Plain:
    def __init__(self):
        self.weight = torch.zeros(1)
    @property
    def prop(self):
        return self.weight

lin = nn.Linear(4, 4)
lin.plain = 1.0                      # __dict__에 들어가는 일반 속성
obj = Plain()
p = nn.Parameter(torch.zeros(4, 4))

cases = {
    "obj.weight (일반 클래스, __dict__)": "obj.weight",
    "obj.prop (property)": "obj.prop",
    "lin.plain (Module, __dict__)": "lin.plain",
    "lin.training (Module, __dict__)": "lin.training",
    "lin.weight (Module, __getattr__)": "lin.weight",
    "lin._parameters['weight']": "lin._parameters['weight']",
    "obj.weight = t (일반 대입)": "obj.weight = t",
    "lin.plain = 1.0 (Module 일반 대입)": "lin.plain = 1.0",
    "lin.weight = p (Parameter 대입)": "lin.weight = p",
}
g = {"obj": obj, "lin": lin, "p": p, "t": torch.zeros(1)}
N, R = 200_000, 25
for stmt in cases.values():      # 워밍업
    timeit.timeit(stmt, globals=g, number=N)
res = {}
for label, stmt in cases.items():
    ts = [t / N * 1e9 for t in timeit.repeat(stmt, globals=g, number=N, repeat=R)]
    res[label] = (statistics.median(ts), statistics.stdev(ts))
    print(f"{label:40s} {res[label][0]:7.1f} ns  (sd {res[label][1]:.1f})")
print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, number={N}, repeat={R}")
```

```text
obj.weight (일반 클래스, __dict__)               21.6 ns  (sd 2.6)
obj.prop (property)                         38.6 ns  (sd 4.4)
lin.plain (Module, __dict__)                37.7 ns  (sd 5.7)
lin.training (Module, __dict__)             37.7 ns  (sd 6.7)
lin.weight (Module, __getattr__)           213.2 ns  (sd 14.2)
lin._parameters['weight']                   54.9 ns  (sd 7.8)
obj.weight = t (일반 대입)                      21.5 ns  (sd 2.9)
lin.plain = 1.0 (Module 일반 대입)            1681.4 ns  (sd 244.9)
lin.weight = p (Parameter 대입)             1153.9 ns  (sd 295.3)
Python 3.12.13, torch 2.11.0+cu128, number=200000, repeat=25
```

CPU 한 스레드에서 쟀고, 문장마다 200,000회 실행을 워밍업 1번 뒤 25번 반복해 중앙값을 구했다. 다른 작업도 함께 도는 컴퓨터라서 측정할 때는 작업이 겹치지 않게 했다. 같은 스크립트를 반복 15번으로 먼저 돌렸을 때는 표준편차가 더 컸다(`lin.weight` 281.4 ± 116.0 ns). 글에는 반복 25번으로 다시 돌린 두 번째 실행 결과를 싣는다. 첫 실행도 작업이 겹치지 않게 하고 쟀지만, 미처 막지 못한 다른 CPU 작업이 겹쳤던 것으로 보인다.

![속성 접근 비용](/assets/img/posts/python-descriptors-nn-module/attr-access-cost.webp)
_그림 3. `nn.Module`의 파라미터 조회(213 ns)는 같은 모듈의 `__dict__` 속성 조회(38 ns)보다 약 6배 느리고, `Module`에 대입하는 비용은 일반 객체의 50~80배이다. 가로축은 로그 축이다. (출처: 직접 작성)_

| 연산 | 경로 | 중앙값 (ns) | 일반 객체 대비 |
|---|---|---|---|
| `obj.weight` | `__dict__` | **21.6** | 1.0× |
| `lin.training` | `__dict__` | 37.7 | 1.7× |
| `lin._parameters['weight']` | `__dict__` + dict 조회 | 54.9 | 2.5× |
| `lin.weight` | 기본 조회 실패 → `__getattr__` | 213.2 | 9.9× |
| `obj.weight = t` | `object.__setattr__` | **21.5** | 1.0× |
| `lin.weight = p` | `Module.__setattr__` → `register_parameter` | 1153.9 | 54× |
| `lin.plain = 1.0` | `Module.__setattr__` → 마지막 `else` | 1681.4 | 78× |

`lin.training`(37.7 ns)이 일반 클래스의 `obj.weight`(21.6 ns)보다 느린 것은 `Linear`가 `__getattr__`을 정의한 클래스라서 CPython이 더 일반적인 조회 경로를 쓰기 때문으로 보인다. 이 부분은 CPython 소스로 확인하지 않은 글쓴이의 해석이다. `lin.weight`는 기본 조회가 세 클래스와 `__dict__`를 모두 뒤진 뒤 `AttributeError`를 만들고 다시 파이썬 함수 `__getattr__`을 호출한다. 그 비용이 213.2 ns이다.

대입 결과는 예상과 달랐다. 일반 값 대입(`lin.plain = 1.0`)이 파라미터 대입보다 느리다. 원인은 `isinstance` 검사이다. `Parameter`와 `Buffer`는 메타클래스(`_ParameterMeta`, `_BufferMeta`, `torch/nn/parameter.py`)에 파이썬으로 짠 `__instancecheck__`를 둔다. `_is_param` 플래그가 붙은 텐서도 `Parameter`로 인정하기 위해서이다. 이 검사 비용을 따로 쟀다.

```python
# __setattr__ 안의 isinstance 검사 비용. Parameter·Buffer는 메타클래스에 파이썬 __instancecheck__가 있다. (import 줄임)
g = {"nn": nn, "Buffer": Buffer, "x": 1.0, "p": nn.Parameter(torch.zeros(1))}
cases = {
    "isinstance(1.0, nn.Module)": "isinstance(x, nn.Module)",
    "isinstance(1.0, nn.Parameter)": "isinstance(x, nn.Parameter)",
    "isinstance(1.0, Buffer)": "isinstance(x, Buffer)",
    "isinstance(p, nn.Parameter)": "isinstance(p, nn.Parameter)",
}
N, R = 200_000, 25
for s in cases.values():
    timeit.timeit(s, globals=g, number=N)
for label, s in cases.items():
    ts = [t / N * 1e9 for t in timeit.repeat(s, globals=g, number=N, repeat=R)]
    print(f"{label:32s} {statistics.median(ts):7.1f} ns  (sd {statistics.stdev(ts):.1f})")
```

```text
[labpy] 잠금 대기 46s
isinstance(1.0, nn.Module)          32.0 ns  (sd 2.7)
isinstance(1.0, nn.Parameter)      250.6 ns  (sd 17.4)
isinstance(1.0, Buffer)            237.1 ns  (sd 6.4)
isinstance(p, nn.Parameter)         22.7 ns  (sd 3.1)
```

값이 `Parameter`가 아닐 때 `isinstance(x, nn.Parameter)`는 250.6 ns로, 일반 클래스 검사(`nn.Module`, 32.0 ns)의 약 8배이다. 값의 타입이 정확히 `Parameter`이면 CPython이 `__instancecheck__`를 부르기 전에 타입 일치를 확인해 곧장 `True`를 내므로 22.7 ns이다. 일반 값 대입은 `Parameter`·`Buffer` 검사 두 번을 모두 비싼 경로로 지나간다. 이 두 번만 합쳐도 약 490 ns이다.

이 수치가 실제 학습에 주는 영향은 작다. `forward` 한 번에 `self.conv1.weight` 같은 조회가 300번 일어난다고 잡아도 약 64 µs이다. 영향이 커지는 것은 작은 모델을 CPU에서 아주 많이 부르거나, `forward` 안에서 `self.cache = x`처럼 매 스텝 `Module`에 대입하는 경우이다. 대입은 한 번에 1~2 µs이다. 자주 도는 루프에서는 지역 변수로 받아 두거나(`w = self.weight`) 대입을 피한다. `torch.compile`을 쓰면 Dynamo가 추적 시점에 속성 접근을 풀어 그래프에 넣으므로, 컴파일된 그래프 안에서는 이 조회가 반복되지 않는다. 가드 검사 비용은 따로 남는다.

## 9. 체크리스트

- 서브모듈 여러 개는 `nn.ModuleList`·`nn.ModuleDict`, 파라미터 여러 개는 `nn.ParameterList`·`nn.ParameterDict`에 넣는다. 일반 `list`·`dict`·`tuple`에 넣으면 `parameters()`, `.to()`, `state_dict()`, `train()`/`eval()`에서 모두 빠진다.
- `super().__init__()`은 `__init__`의 첫 줄에 둔다.
- 저장할 텐서 상태는 `register_buffer`로, 다시 만들 수 있는 캐시는 `persistent=False`로 등록한다. 일반 `self.t = tensor`는 쓰지 않는다.
- 이미 등록된 파라미터의 값을 바꿀 때는 `torch.no_grad()` 안에서 `copy_`·`mul_`을 쓴다. 다른 종류로 바꾸려면 `del`로 먼저 지운다.
- 파라미터는 클래스 본문이 아닌 `__init__`에서 만든다.
- `nn.Module`의 property 안에서 `AttributeError`가 나면 메시지가 property 이름을 가리킨다. 원인은 getter 안에 있다.
- 등록 여부는 `print(model)`과 `[n for n, _ in model.named_parameters()]`로 확인한다. `model.__dict__`에 파라미터가 보이면 오히려 등록되지 않은 것이다.

## 10. 정리

- 파이썬은 `obj.name`을 데이터 디스크립터 → 인스턴스 `__dict__` → 비데이터 디스크립터·클래스 속성 → `__getattr__` 순서로 찾는다. 함수, `property`, `classmethod`는 모두 디스크립터이다.
- `nn.Module.__setattr__`은 `isinstance`로 `Parameter`·`Module`·`Buffer`를 골라 `_parameters`·`_modules`·`_buffers`에 넣는다. 나머지는 `__dict__`로 간다. `list`가 빠지는 이유가 이것이다.
- 값이 `__dict__`에 없으므로 기본 조회가 실패하고 `nn.Module.__getattr__`이 세 dict에서 찾아 준다. 클래스에 같은 이름의 property가 있으면 그쪽이 먼저이다. `parametrize`가 이 순서를 이용한다.
- 같은 이름에 다른 종류를 다시 대입하면 방향에 따라 저장소가 옮겨지거나 `TypeError`가 난다. 파라미터 이름에 일반 텐서나 `Module`을, 서브모듈 이름에 일반 텐서를 대입하면 막힌다.
- 같은 구조를 50줄 남짓의 `MiniModule`로 다시 만들면 `named_parameters()`와 `torch.optim`이 그대로 동작한다.
- 파라미터 조회는 213 ns, `Module` 대입은 1~2 µs이다. 대부분의 학습에서는 무시할 수 있지만 자주 도는 파이썬 루프에서는 드러난다.

다음 글 [메타클래스와 `__init_subclass__`]({% post_url 2025-03-18-python-metaclass-registry %})에서는 클래스를 만드는 시점에 끼어드는 훅으로 모델 레지스트리를 만든다. 이 글 8장의 `_ParameterMeta.__instancecheck__`도 메타클래스의 한 쓰임이다. 등록된 파라미터가 `backward`에서 어떻게 기울기를 받는지는 [Autograd 계산 그래프 따라가기]({% post_url 2025-04-22-pytorch-autograd-graph-internals %})에서 다룬다.

## 참고 자료

- Python 문서, Descriptor HowTo Guide: <https://docs.python.org/3/howto/descriptor.html>
- Python 언어 레퍼런스, Customizing attribute access: <https://docs.python.org/3/reference/datamodel.html#customizing-attribute-access>
- Python 언어 레퍼런스, Invoking Descriptors: <https://docs.python.org/3/reference/datamodel.html#invoking-descriptors>
- CPython 소스, `Objects/object.c`(`_PyObject_GenericGetAttrWithDict`): <https://github.com/python/cpython/blob/3.12/Objects/object.c>
- PyTorch 소스, `torch/nn/modules/module.py`(`Module.__init__`, `__setattr__`, `__getattr__`, `__delattr__`, `register_buffer`, `register_parameter`, `_named_members`, `__dir__`): <https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/module.py>
- PyTorch 소스, `torch/nn/parameter.py`(`Parameter`, `Buffer`, `_ParameterMeta`, `_BufferMeta`): <https://github.com/pytorch/pytorch/blob/main/torch/nn/parameter.py>
- PyTorch 소스, `torch/nn/utils/parametrize.py`(`_inject_new_class`, `_inject_property`): <https://github.com/pytorch/pytorch/blob/main/torch/nn/utils/parametrize.py>
- PyTorch 문서, `torch.nn.Module`: <https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html>
- PyTorch 튜토리얼, Parametrizations Tutorial: <https://docs.pytorch.org/tutorials/intermediate/parametrizations.html>
