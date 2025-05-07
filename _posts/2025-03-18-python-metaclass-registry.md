---
title: "[Python] 메타클래스와 __init_subclass__: 모델·백본 레지스트리 만들기"
date: 2025-03-18 21:04:00 +0900
last_modified_at: 2025-03-20 21:31:00 +0900
categories: [Python, Internals]
tags: [python, metaclass, init-subclass, registry, decorator, entry-points, pytorch, torchvision]
description: "config 문자열로 모델 클래스를 찾는 레지스트리를 데코레이터, __init_subclass__, 메타클래스로 각각 만들고 클래스 생성 순서와 import 시점 함정을 실험으로 확인한다."
---

> - **먼저 읽을 글**: [디스크립터와 nn.Module의 파라미터 등록]({% post_url 2025-03-13-python-descriptors-nn-module %})
> - **다루는 API**: `type`, `__prepare__`, `__set_name__`, `__init_subclass__`, `importlib.metadata.entry_points`, `torchvision.models.get_model`
{: .prompt-tip }

> 학습 스크립트가 YAML의 `backbone: resnet50`을 읽어 모델을 만든다. 새 백본 파일을 추가하고 이름까지 맞췄는데 `KeyError: 'convnext_t'`가 난다. 클래스는 분명히 `@register`로 등록했다. 그 파일을 아무도 import 하지 않은 것이 원인이다.

문자열 이름으로 클래스를 찾는 레지스트리(registry)는 timm, mmengine, Hugging Face Transformers, torchvision이 모두 쓰는 패턴이다. 만드는 방법은 데코레이터, `__init_subclass__`, 메타클래스(metaclass) 세 가지이다. 세 방법은 클래스 생성 과정의 서로 다른 단계에 끼어든다. 이 글에서는 클래스 생성 순서를 먼저 출력해 보고 세 방식을 같은 문제에 적용한 뒤, 실전 레지스트리와 함정을 정리한다.

## 1. 클래스 문이 실행될 때 일어나는 일

`class` 문은 선언이 아니라 실행되는 문장이다. 인터프리터는 이 문장을 만나면 메타클래스를 골라 다음 순서로 호출한다(Python 문서 Data model, "Customizing class creation" 절).

1. 메타클래스 결정: 명시한 `metaclass=`와 모든 부모의 메타클래스 가운데 가장 하위의 것을 고른다.
2. `__prepare__`: 클래스 본문이 쓸 네임스페이스(namespace) dict를 만든다.
3. 클래스 본문을 그 네임스페이스에서 실행한다.
4. `metaclass(name, bases, namespace, **kwargs)`를 호출한다. 이 호출이 `__new__`와 `__init__`으로 이어진다.

`type.__new__`는 클래스 객체를 만든 직후 두 가지 일을 더 한다. 네임스페이스의 속성마다 `__set_name__`을 부르고 부모 클래스의 `__init_subclass__`를 부른다. 아래 스크립트는 각 훅에 `print`를 넣어 순서를 확인한다.

```python
# 01_class_creation.py
class Field:
    def __set_name__(self, owner, name):
        print(f"  [4] Field.__set_name__(owner={owner.__name__}, name={name!r})")
        self.name = name

class TraceMeta(type):
    @classmethod
    def __prepare__(mcls, name, bases, **kw):
        print(f"  [1] TraceMeta.__prepare__({name!r}, kw={kw})")
        return {}
    def __new__(mcls, name, bases, ns, **kw):
        print(f"  [3] TraceMeta.__new__({name!r}, ns keys={[k for k in ns if not k.startswith('__')]})")
        cls = super().__new__(mcls, name, bases, ns, **kw)
        print(f"  [6] type.__new__ 반환 -> {cls.__name__}")
        return cls
    def __init__(cls, name, bases, ns, **kw):
        print(f"  [7] TraceMeta.__init__({name!r})")
        super().__init__(name, bases, ns, **kw)

class Base(metaclass=TraceMeta):
    def __init_subclass__(cls, **kw):
        print(f"  [5] Base.__init_subclass__({cls.__name__}, kw={kw})")
        super().__init_subclass__()

print("=== class Child(Base, tag='x') 정의 시작 ===")
class Child(Base, tag="x"):
    print("  [2] 클래스 본문 실행 중")
    width = Field()
    def forward(self): ...
print("=== 정의 끝 ===")
print("type(Child) =", type(Child))

print("\n=== type()으로 같은 클래스 만들기 ===")
def forward(self): return "forward"
Dyn = type("Dyn", (object,), {"depth": 50, "forward": forward})
print(Dyn, Dyn.depth, Dyn().forward(), type(Dyn))
```

```text
  [1] TraceMeta.__prepare__('Base', kw={})
  [3] TraceMeta.__new__('Base', ns keys=[])
  [6] type.__new__ 반환 -> Base
  [7] TraceMeta.__init__('Base')
=== class Child(Base, tag='x') 정의 시작 ===
  [1] TraceMeta.__prepare__('Child', kw={'tag': 'x'})
  [2] 클래스 본문 실행 중
  [3] TraceMeta.__new__('Child', ns keys=['width', 'forward'])
  [4] Field.__set_name__(owner=Child, name='width')
  [5] Base.__init_subclass__(Child, kw={'tag': 'x'})
  [6] type.__new__ 반환 -> Child
  [7] TraceMeta.__init__('Child')
=== 정의 끝 ===
type(Child) = <class '__main__.TraceMeta'>

=== type()으로 같은 클래스 만들기 ===
<class '__main__.Dyn'> 50 forward <class 'type'>
```

출력에서 네 가지를 읽을 수 있다.

- `Base`를 정의할 때는 `[5]`가 없다. `__init_subclass__`는 이 메서드를 정의한 클래스 자신에게는 불리지 않고 하위 클래스가 생길 때만 불린다.
- `[4]`와 `[5]`는 `[6]`보다 먼저 찍힌다. 두 훅 모두 `type.__new__` 안에서 호출된다는 뜻이다. CPython에서는 `Objects/typeobject.c`의 `type_new_impl`이 `type_new_set_names()`와 `type_new_init_subclass()`를 차례로 부른다.
- 클래스 머리의 키워드 인자 `tag="x"`는 `__prepare__`, `__new__`를 거쳐 `__init_subclass__`까지 그대로 전달된다. 이 경로 덕분에 `class ResNet50(Backbone, name="resnet50")` 같은 문법이 가능하다.
- `type(name, bases, ns)`를 직접 불러도 같은 클래스가 생긴다. `class` 문은 이 호출을 감싼 문법이다.

![클래스 생성 순서](/assets/img/posts/python-metaclass-registry/class-creation.webp)
_그림 1. class 문 하나가 실행될 때의 호출 순서와 세 레지스트리 방식이 끼어드는 지점이다. 데코레이터는 클래스가 완성된 뒤 마지막에 적용된다. (출처: 직접 작성)_

`__set_name__`은 [4번 글]({% post_url 2025-03-13-python-descriptors-nn-module %})에서 다룬 디스크립터가 자기 속성 이름을 알게 해 주는 훅이다. 레지스트리 입장에서는 ③(메타클래스 `__new__`), ⑤(`__init_subclass__`), ⑦(데코레이터) 세 지점이 등록 위치 후보이다.

## 2. 세 방식으로 같은 레지스트리 만들기

"이름 → 클래스" dict를 채우는 같은 일을 세 방식으로 구현했다.

```python
# 02_three_ways.py
import torch.nn as nn

# (1) 데코레이터 레지스트리
DECO = {}
def register(name):
    def deco(cls):
        DECO[name] = cls
        return cls
    return deco

@register("resnet18")
class ResNet18(nn.Module): ...
@register("vit_tiny")
class ViTTiny(nn.Module): ...
print("[데코레이터]       ", sorted(DECO))

# (2) __init_subclass__ (PEP 487)
class Backbone(nn.Module):
    registry = {}
    def __init_subclass__(cls, name=None, **kw):
        super().__init_subclass__(**kw)
        if name is not None:          # name 없는 중간 추상 클래스는 등록하지 않는다
            Backbone.registry[name] = cls

class ConvBase(Backbone): ...                     # 중간 클래스
class ResNet50(ConvBase, name="resnet50"): ...
class ConvNeXtT(ConvBase, name="convnext_t"): ...
print("[__init_subclass__]", sorted(Backbone.registry))

# (3) 메타클래스
class RegistryMeta(type):
    registry = {}
    def __new__(mcls, name, bases, ns, **kw):
        cls = super().__new__(mcls, name, bases, ns, **kw)
        if bases:                     # 루트 클래스 자신은 빼기
            mcls.registry[ns.get("NAME", name.lower())] = cls
        return cls

class MetaBackbone(metaclass=RegistryMeta): ...
class EfficientNetB0(MetaBackbone): NAME = "efficientnet_b0"
class MobileNetV3(MetaBackbone): ...
print("[메타클래스]       ", sorted(RegistryMeta.registry))
print("type(ResNet50)       =", type(ResNet50).__name__)
print("type(EfficientNetB0) =", type(EfficientNetB0).__name__)

# 메타클래스 방식은 nn.Module과 섞을 때 기반 메타클래스를 맞춰야 한다
try:
    class Bad(MetaBackbone, nn.Module): ...
    print("Bad 생성 성공, type =", type(Bad).__name__, "/ 등록:", "bad" in RegistryMeta.registry)
except TypeError as e:
    print("TypeError:", e)
```

```text
[데코레이터]        ['resnet18', 'vit_tiny']
[__init_subclass__] ['convnext_t', 'resnet50']
[메타클래스]        ['efficientnet_b0', 'mobilenetv3']
type(ResNet50)       = type
type(EfficientNetB0) = RegistryMeta
Bad 생성 성공, type = RegistryMeta / 등록: True
```

세 방식 모두 dict를 채운다. 차이는 등록 대상과 부작용에 있다.

- **데코레이터**는 붙인 클래스만 등록한다. 클래스뿐 아니라 함수도 등록할 수 있다. torchvision과 timm은 클래스가 아니라 빌더 함수(`def resnet50(**kwargs)`)를 등록하는데, 이 방식은 데코레이터로만 가능하다.
- **`__init_subclass__`**는 기반 클래스를 상속하기만 하면 등록한다. 등록을 잊을 수 없다는 장점이 있다. 반대로 중간 클래스(`ConvBase`)까지 등록되지 않게 `name is not None` 같은 조건을 넣어야 한다.
- **메타클래스**는 하위 클래스의 `type()` 자체를 바꾼다. `type(EfficientNetB0)`가 `RegistryMeta`가 되고 이후 그 클래스 계층에 들어오는 모든 클래스가 이 메타클래스를 따라야 한다. `Bad`는 `nn.Module`과 섞어도 성공했는데, `nn.Module`의 메타클래스가 평범한 `type`이기 때문이다. 메타클래스가 따로 있는 기반 클래스와 섞으면 4장에서 보듯 충돌한다.

PEP 487이 `__init_subclass__`와 `__set_name__`을 도입하면서 든 동기는 메타클래스를 쓰던 흔한 용도 대부분을 메타클래스 없이 처리하는 것이다. 하위 클래스 등록은 PEP가 직접 드는 예시이다. 메타클래스가 꼭 필요한 경우는 `__prepare__`로 네임스페이스 자체를 바꾸거나(Enum이 이름 중복을 막는 방식), `__instancecheck__`처럼 클래스 객체의 동작을 바꿀 때이다. PyTorch의 `nn.Parameter`가 메타클래스 `_ParameterMeta`를 쓰는 것은 후자에 해당한다. 이 메타클래스 덕분에 `isinstance(t, Parameter)`는 `_is_param` 플래그를 가진 일반 텐서에도 참을 돌려준다(`torch/nn/parameter.py`).

방식에 따라 클래스 정의 시간이 얼마나 다른지도 재 보았다. 각 방식으로 `nn.Module` 하위 클래스를 5000번 정의하는 측정을 6번 반복하고, 첫 회를 버린 5회의 중앙값을 적었다(`timeit`, 다른 측정과 겹치지 않게 실행, CPU).

```python
# 08_bench.py (setup 부분은 줄임: 위 02번 코드와 같은 Base, RegistryMeta, register를 정의)
stmts = {
    "일반 클래스(등록 없음)": "class C(Plain): pass",
    "데코레이터":           "@register('c')\nclass C(nn.Module): pass",
    "__init_subclass__":    "class C(Base, name='c'): pass",
    "메타클래스":           "class C(MBase): pass",
}
N, R = 5000, 6
for k, s in stmts.items():
    t = timeit.repeat(s, setup, number=N, repeat=R)[1:]
    us = [x / N * 1e6 for x in t]
    print(f"{k:24s} {statistics.median(us):6.2f} us/클래스  (min {min(us):.2f}, max {max(us):.2f})")
lk = timeit.repeat("REG['resnet50']", "REG={f'm{i}':i for i in range(1000)}; REG['resnet50']=1", number=10**6, repeat=R)[1:]
print(f"{'dict 조회(1000개 중)':24s} {statistics.median(lk)*1e3:6.2f} ns/회")
```

```text
[labpy] 잠금 대기 34s
Python 3.12.13, number=5000, repeat=6 (첫 repeat는 워밍업으로 버림)
일반 클래스(등록 없음)              4.86 us/클래스  (min 3.86, max 5.29)
데코레이터                      3.53 us/클래스  (min 3.49, max 4.59)
__init_subclass__          4.56 us/클래스  (min 4.25, max 6.60)
메타클래스                      5.56 us/클래스  (min 4.33, max 6.62)
dict 조회(1000개 중)          21.34 ns/회
```

| 방식 | 클래스 1개 정의 (중앙값) | 등록 위치 | 함수 등록 | `type(cls)` |
|---|---|---|---|---|
| 일반 클래스 | 4.86 µs | 없음 | - | `type` |
| 데코레이터 | **3.53 µs** | ⑦ 정의 후 | 가능 | `type` |
| `__init_subclass__` | 4.56 µs | ⑤ `type.__new__` 안 | 불가 | `type` |
| 메타클래스 | 5.56 µs | ③ `__new__` | 불가 | 사용자 메타클래스 |

차이는 µs 단위이고 min·max 범위가 서로 겹친다. "일반 클래스"가 데코레이터보다 느리게 나온 것도 상속 단계가 하나 더 있는 `Plain`을 부모로 쓴 영향과 측정 잡음으로 보인다. 모델 클래스는 수십~수백 개이므로 정의 비용은 선택 기준이 되지 못한다. 조회는 dict 한 번(21 ns)이라 학습 루프 바깥에서 한 번 부르는 비용도 무시할 수 있다. 방식은 위 표의 오른쪽 세 열을 보고 고른다.

## 3. 실전: config로 백본을 만드는 레지스트리

실제로 쓰려면 dict 하나로는 부족하다. 다음 네 가지를 더했다.

- 중복 이름 오류: 다른 파일에서 같은 이름을 등록하면 어느 클래스가 남았는지 알 수 없게 된다.
- 별칭(alias)과 대소문자 무시: config에 `R50`이라고 써도 찾는다.
- 오타 힌트: 없는 이름이면 `difflib`으로 비슷한 이름을 알려 준다.
- kwargs 검증: `inspect.signature`로 생성자가 받지 않는 키를 미리 잡는다. 오타 난 키가 `**kwargs`에 조용히 묻히는 일을 막는다.

```python
# registry.py
import difflib
import inspect

class Registry:
    """이름 -> 클래스(또는 함수) 매핑. 중복 검사, 별칭, kwargs 검증을 한다."""
    def __init__(self, name):
        self.name = name
        self._obj = {}      # 정식 이름 -> 객체
        self._alias = {}    # 별칭 -> 정식 이름

    def register(self, name=None, *, aliases=(), force=False):
        def deco(obj):
            key = (name or obj.__name__).lower()
            for k in (key, *aliases):
                if not force and (k in self._obj or k in self._alias):
                    old = self.get(k)
                    raise KeyError(f"{self.name}: '{k}'은 이미 "
                                   f"{old.__module__}.{old.__qualname__}로 등록돼 있다")
            self._obj[key] = obj
            for a in aliases:
                self._alias[a.lower()] = key
            return obj
        return deco

    def get(self, name):
        key = self._alias.get(name.lower(), name.lower())
        if key not in self._obj:
            hint = difflib.get_close_matches(key, list(self._obj) + list(self._alias), n=3)
            raise KeyError(f"{self.name}: '{name}' 없음. 비슷한 이름: {hint}")
        return self._obj[key]

    def build(self, cfg):
        cfg = dict(cfg)
        cls = self.get(cfg.pop("type"))
        sig = inspect.signature(cls)
        has_var_kw = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
        unknown = set(cfg) - set(sig.parameters)
        if unknown and not has_var_kw:
            raise TypeError(f"{cls.__name__}{sig}: 모르는 인자 {sorted(unknown)}")
        return cls(**cfg)
    # __contains__, __repr__ 생략

BACKBONES = Registry("backbone")
```

데코레이터 방식을 고른 이유는 두 가지이다. 클래스와 빌더 함수를 모두 받을 수 있고, 기반 클래스를 강요하지 않아 외부 모델(예: torchvision 클래스)도 한 줄로 등록할 수 있다. `build()`가 `cfg`를 복사한 뒤 `type`을 꺼내는 구조는 mmengine의 `build_from_cfg`와 같다.

```python
# 03_backbone_registry.py
import torch
import torch.nn as nn
from registry import BACKBONES

@BACKBONES.register("resnet50", aliases=("r50",))
class ResNet50(nn.Module):
    def __init__(self, out_dim=2048, pretrained=False):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 7, 2, 3)
        self.head = nn.Linear(64, out_dim)
    def forward(self, x):
        return self.head(self.stem(x).mean((2, 3)))

@BACKBONES.register("vit_s16")
class ViTSmall(nn.Module):
    def __init__(self, img_size=224, patch=16, dim=384):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, patch, patch)
    def forward(self, x):
        return self.proj(x).flatten(2).mean(-1)

print(BACKBONES)

cfg = {"type": "R50", "out_dim": 512}          # 대소문자·별칭 모두 받는다
model = BACKBONES.build(cfg)
print(type(model).__name__, model(torch.randn(2, 3, 64, 64)).shape)

for bad in [{"type": "resnet_50"},
            {"type": "vit_s16", "patch_size": 32}]:
    try:
        BACKBONES.build(bad)
    except (KeyError, TypeError) as e:
        print(type(e).__name__, "->", e)

try:
    @BACKBONES.register("resnet50")
    class ResNet50v2(nn.Module): ...
except KeyError as e:
    print("KeyError ->", e)
```

```text
Registry(backbone, ['resnet50', 'vit_s16'], aliases={'r50': 'resnet50'})
ResNet50 torch.Size([2, 512])
KeyError -> "backbone: 'resnet_50' 없음. 비슷한 이름: ['resnet50']"
TypeError -> ViTSmall(img_size=224, patch=16, dim=384): 모르는 인자 ['patch_size']
KeyError -> "backbone: 'resnet50'은 이미 __main__.ResNet50로 등록돼 있다"
```

`patch_size`는 실제 인자 이름 `patch`의 흔한 오타이다. 생성자가 `**kwargs`를 받는 클래스였다면 이 키는 오류 없이 버려지고 학습은 패치 크기 16으로 돌았을 것이다. 검증은 `**kwargs`가 없을 때만 하도록 했다. `KeyError` 메시지에 따옴표가 붙는 것은 `KeyError.__str__`이 인자를 `repr`로 출력하기 때문이다.

## 4. 함정

### 4.1 등록은 import 될 때 일어난다

데코레이터, `__init_subclass__`, 메타클래스 모두 클래스 문이 실행될 때 등록한다. 클래스 문은 모듈이 import 될 때 실행된다. 따라서 모델 파일을 import 하지 않으면 레지스트리는 비어 있다. 도입부의 `KeyError`가 이 경우이다. 아래 실험에서는 패키지 `mylib/models/{resnet,vit}.py`가 각각 백본을 하나씩 등록한다. 이 구조에서 레지스트리가 채워지는 세 경로를 차례로 확인한다. 세 번째 경로에 쓰려고 `plugin_site/`에 가짜 배포 메타데이터(`myplugin-0.1.dist-info/entry_points.txt`)를 두었다.

```text
# plugin_site/myplugin-0.1.dist-info/entry_points.txt
[mylib.backbones]
my_convnet = myplugin
```

```python
# 04_import_time.py
import importlib, pkgutil, sys
from importlib.metadata import entry_points
from mylib.registry import BACKBONES

print("1) 레지스트리만 import:", BACKBONES)

try:
    BACKBONES.get("resnet50")
except KeyError as e:
    print("   KeyError ->", e)

print("2) 하위 모듈을 명시적으로 import")
importlib.import_module("mylib.models.resnet")
print("  ", BACKBONES)

print("3) 패키지의 모든 하위 모듈을 훑어 import")
import mylib.models
for m in pkgutil.iter_modules(mylib.models.__path__, "mylib.models."):
    importlib.import_module(m.name)
print("  ", BACKBONES)

print("4) entry points로 외부 패키지 찾기")
sys.path.insert(0, "plugin_site")       # pip install 한 것과 같은 효과(dist-info가 sys.path에 있음)
eps = entry_points(group="mylib.backbones")
print("   찾은 entry point:", [(ep.name, ep.value) for ep in eps])
for ep in eps:
    ep.load()                            # 이때 myplugin 모듈이 import 되며 등록된다
print("  ", BACKBONES)
```

```text
1) 레지스트리만 import: Registry(backbone, [], aliases={})
   KeyError -> "backbone: 'resnet50' 없음. 비슷한 이름: []"
2) 하위 모듈을 명시적으로 import
  (mylib.models.resnet import 실행)
   Registry(backbone, ['resnet50'], aliases={})
3) 패키지의 모든 하위 모듈을 훑어 import
  (mylib.models.vit import 실행)
   Registry(backbone, ['resnet50', 'vit_s16'], aliases={})
4) entry points로 외부 패키지 찾기
   찾은 entry point: [('my_convnet', 'myplugin')]
  (myplugin import 실행)
   Registry(backbone, ['my_convnet', 'resnet50', 'vit_s16'], aliases={})
```

3)에서 `resnet` 모듈은 다시 실행되지 않았다. 이미 `sys.modules`에 있는 모듈은 `import_module`이 캐시를 돌려주므로 중복 등록 오류가 나지 않는다. 세 경로는 실제 라이브러리에서 다음과 같이 쓰인다.

- 명시적 import: `torchvision/models/__init__.py`가 `from .resnet import *`처럼 모든 모델 모듈을 나열한다. 그래서 `import torchvision`만 해도 121개 모델이 등록된다(5장).
- 패키지 순회: `torch/_dynamo/utils.py`의 `import_submodule()`은 디렉터리의 `.py` 파일을 정렬해 모두 import 한다. `torch._dynamo` 백엔드 레지스트리가 이 함수로 `backends/` 아래 모듈을 불러온다.
- entry points: 패키지 메타데이터에 그룹 이름으로 진입점을 적어 두면, 그 패키지를 import 하지 않고도 이름과 위치를 알 수 있다. `torch._dynamo`가 `torch_dynamo_backends` 그룹으로 외부 컴파일러 백엔드를 찾는다. 실제 패키지는 `pyproject.toml`의 `[project.entry-points."torch_dynamo_backends"]` 표에 적는다.

![import 시점 등록](/assets/img/posts/python-metaclass-registry/import-time-registration.webp)
_그림 2. build()가 이름을 찾으려면 등록 코드가 들어 있는 모듈이 먼저 import 되어 있어야 한다. 그 모듈을 불러오는 세 경로와 실제 사용처이다. (출처: 직접 작성)_

모든 모델을 미리 import 하면 시작이 느려진다. `torch._dynamo`는 이를 피하려고 처음 문자열 조회가 들어올 때까지 import를 미룬다. `torch/_dynamo/backends/registry.py`의 `lookup_backend()`는 이름이 `_BACKENDS`에 없으면 `_lazy_import()`를 부르고, 이 함수는 `functools.cache`로 한 번만 실행된다. 그 비용을 재 보았다(다른 측정과 겹치지 않게 1회 실행).

```python
# 09_lazy_cost.py
import sys, time
t0 = time.perf_counter(); import torch; t1 = time.perf_counter()
import torch._dynamo.backends.registry as reg
before = len(sys.modules)
print(f"import torch: {t1-t0:.2f} s, 등록된 백엔드: {len(reg._BACKENDS)}")
t2 = time.perf_counter(); fn = reg.lookup_backend("inductor"); t3 = time.perf_counter()
print(f"첫 lookup_backend('inductor'): {t3-t2:.2f} s, 등록 {len(reg._BACKENDS)}개, "
      f"새로 import된 모듈 {len(sys.modules)-before}개")
t4 = time.perf_counter(); reg.lookup_backend("inductor"); t5 = time.perf_counter()
print(f"두 번째 lookup: {(t5-t4)*1e6:.1f} us")
```

```text
[labpy] 잠금 대기 14s
import torch: 4.45 s, 등록된 백엔드: 0
첫 lookup_backend('inductor'): 1.24 s, 등록 23개, 새로 import된 모듈 407개
두 번째 lookup: 2.0 us
```

`import torch` 직후 백엔드 레지스트리는 비어 있다. 첫 조회 한 번에 모듈 407개가 import 되며 1.24초가 걸렸고, 두 번째 조회는 2.0 µs였다. 1회 측정이라 절대값보다 자릿수 차이로 읽어야 한다. 이처럼 레지스트리가 커지면 "언제 import 하는가"가 설계 문제가 된다.

### 4.2 메타클래스 충돌

파생 클래스의 메타클래스는 모든 부모의 메타클래스의 하위 클래스여야 한다. 그렇지 않으면 클래스를 만들 수 없다. 메타클래스 레지스트리가 위험한 것은 이 때문이다.

```python
# 05_metaclass_conflict.py
from abc import ABC, ABCMeta, abstractmethod
import torch
import torch.nn as nn

print("type(nn.Module)    =", type(nn.Module))
print("type(torch.Tensor) =", type(torch.Tensor))
print("type(nn.Parameter) =", type(nn.Parameter))
print("type(ABC)          =", type(ABC))

# nn.Module(type) + ABC(ABCMeta): ABCMeta가 type의 하위라서 충돌 없음
class AbstractBackbone(nn.Module, ABC):
    @abstractmethod
    def forward_features(self, x): ...
print("\nnn.Module + ABC ->", type(AbstractBackbone).__name__)
try:
    AbstractBackbone()
except TypeError as e:
    print("  추상 클래스 생성 ->", e)

class RegistryMeta(type):
    registry = {}
    def __new__(mcls, name, bases, ns, **kw):
        cls = super().__new__(mcls, name, bases, ns, **kw)
        mcls.registry[name.lower()] = cls
        return cls

class MetaBackbone(nn.Module, metaclass=RegistryMeta): ...

cases = {
    "RegistryMeta 기반 + ABC": lambda: type("X", (MetaBackbone, ABC), {}),
    "torch.Tensor + ABC":     lambda: type("Y", (torch.Tensor, ABC), {}),
}
for title, make in cases.items():
    try:
        make()
        print(f"\n{title} -> 성공")
    except TypeError as e:
        print(f"\n{title} -> TypeError: {e}")

# 해결: 두 메타클래스를 모두 상속한 메타클래스를 만든다
class RegistryABCMeta(RegistryMeta, ABCMeta): ...
class AbstractMetaBackbone(MetaBackbone, ABC, metaclass=RegistryABCMeta):
    @abstractmethod
    def forward_features(self, x): ...
print("\n해결 ->", type(AbstractMetaBackbone).__name__,
      [c.__name__ for c in RegistryABCMeta.__mro__])

# __init_subclass__ 방식은 메타클래스를 늘리지 않으므로 ABC와 그냥 섞인다
class Backbone(nn.Module, ABC):
    registry = {}
    def __init_subclass__(cls, name=None, **kw):
        super().__init_subclass__(**kw)
        if name: Backbone.registry[name] = cls
    @abstractmethod
    def forward_features(self, x): ...
class R50(Backbone, name="resnet50"):
    def forward_features(self, x): return x
print("__init_subclass__ + ABC ->", type(R50).__name__, Backbone.registry)
```

```text
type(nn.Module)    = <class 'type'>
type(torch.Tensor) = <class 'torch._C._TensorMeta'>
type(nn.Parameter) = <class 'torch.nn.parameter._ParameterMeta'>
type(ABC)          = <class 'abc.ABCMeta'>

nn.Module + ABC -> ABCMeta
  추상 클래스 생성 -> Can't instantiate abstract class AbstractBackbone without an implementation for abstract method 'forward_features'

RegistryMeta 기반 + ABC -> TypeError: metaclass conflict: the metaclass of a derived class must be a (non-strict) subclass of the metaclasses of all its bases

torch.Tensor + ABC -> TypeError: metaclass conflict: the metaclass of a derived class must be a (non-strict) subclass of the metaclasses of all its bases

해결 -> RegistryABCMeta ['RegistryABCMeta', 'RegistryMeta', 'ABCMeta', 'type', 'object']
__init_subclass__ + ABC -> ABCMeta {'resnet50': <class '__main__.R50'>}
```

`nn.Module`에 `ABC`를 섞는 것은 안전하다. `nn.Module`의 메타클래스가 `type`이고 `ABCMeta`가 `type`의 하위 클래스라서 `ABCMeta`가 그대로 선택된다. 문제는 메타클래스가 두 갈래로 갈라질 때 생긴다. 직접 만든 `RegistryMeta`와 `ABCMeta`는 서로의 하위가 아니므로 충돌한다. 텐서 하위 클래스도 같은 문제를 겪는다. `torch.Tensor`의 메타클래스는 C로 구현된 `torch._C._TensorMeta`라서 `ABC`와 섞으면 같은 `TypeError`가 난다.

두 메타클래스를 모두 상속한 메타클래스를 만들면 해결된다. `_ParameterMeta`가 `_TensorMeta`를 상속하는 것도 같은 이유이다. 하지만 메타클래스를 쓰는 라이브러리가 하나 더 들어올 때마다 이 조합을 만들어야 한다. `__init_subclass__` 방식은 메타클래스를 늘리지 않으므로 이 문제가 처음부터 없다.

### 4.3 pickle, 체크포인트, reload

pickle은 클래스를 값으로 저장하지 않는다. `모듈 이름 + __qualname__`을 저장하고, 불러올 때 그 경로를 다시 import 해서 찾는다. 레지스트리 이름(`"resnet50"`)은 pickle과 무관하다.

```python
# 06_pickle_reload.py
import importlib, io, pickle, re
import torch
import torch.nn as nn

# (1) 함수 안에서 type()으로 만든 클래스: pickle은 모듈.qualname으로 클래스를 다시 찾는다
def make_backbone(width):
    return type(f"Conv{width}", (nn.Module,), {})
Conv64 = make_backbone(64)            # 전역 이름 Conv64에 묶었다
Tmp = make_backbone(32)               # __qualname__은 'Conv32'인데 전역 이름은 Tmp
for cls in (Conv64, Tmp):
    try:
        pickle.dumps(cls())
        print(f"{cls.__qualname__}: pickle 성공")
    except Exception as e:
        print(f"{cls.__qualname__}: {type(e).__name__}: {e}")

# (2) 모델 객체 통째 저장 vs state_dict + cfg
import mylib.models.resnet                 # resnet50 등록
from mylib.registry import BACKBONES
m = BACKBONES.build({"type": "resnet50", "out_dim": 16})
buf = io.BytesIO(); torch.save(m, buf); buf.seek(0)
try:
    torch.load(buf)                        # PyTorch 2.6부터 weights_only=True가 기본
except Exception as e:
    msg = re.sub(r"\x1b\[[0-9;]*m", "", str(e).splitlines()[0])   # 터미널 색 코드 제거
    print("torch.load(모델 통째) ->", type(e).__name__, msg)
ckpt = {"cfg": {"type": "resnet50", "out_dim": 16}, "state_dict": m.state_dict()}
buf = io.BytesIO(); torch.save(ckpt, buf); buf.seek(0)
ck = torch.load(buf)                       # dict·str·int·텐서만 있으므로 그대로 읽힌다
m2 = BACKBONES.build(ck["cfg"]); m2.load_state_dict(ck["state_dict"])
print("state_dict + cfg ->", type(m2).__name__, "복원 성공")

# (3) 모듈 reload(노트북 셀 재실행과 같은 상황) -> 같은 이름이 두 번 등록된다
try:
    importlib.reload(mylib.models.resnet)
except KeyError as e:
    print("reload ->", e)
```

```text
Conv64: pickle 성공
Conv32: PicklingError: Can't pickle <class '__main__.Conv32'>: attribute lookup Conv32 on __main__ failed
  (mylib.models.resnet import 실행)
torch.load(모델 통째) -> UnpicklingError Weights only load failed. This file can still be loaded, to do so you have two options, do those steps only if you trust the source of the checkpoint. 
state_dict + cfg -> ResNet50 복원 성공
  (mylib.models.resnet import 실행)
reload -> "backbone: 'resnet50'은 이미 mylib.models.resnet.ResNet50로 등록돼 있다"
```

세 결과를 정리한다.

- `type()`으로 동적으로 만든 클래스는 `__qualname__`과 같은 이름으로 모듈 전역에 있어야 pickle 된다. `Conv64`는 우연히 이름이 맞아서 통과했고, `Conv32`는 전역 이름이 `Tmp`라서 실패했다. spawn 방식 DataLoader worker나 `torch.multiprocessing`으로 넘기는 객체가 이런 클래스라면 같은 오류가 난다.
- 모델 객체를 통째로 `torch.save` 하면 클래스 경로가 파일에 들어간다. PyTorch 2.6부터 `torch.load`의 `weights_only` 기본값이 `True`라서 이런 파일은 기본 설정으로 읽히지 않는다. 체크포인트에는 `state_dict`와 레지스트리 config(`{"type": ..., ...}`)만 넣고, 불러올 때 `build()`로 다시 만드는 편이 안전하다. 클래스 파일 위치가 바뀌어도 레지스트리 이름만 유지하면 된다.
- `importlib.reload`나 노트북 셀 재실행은 클래스 문을 다시 실행한다. 메시지의 `ResNet50`은 이름은 같지만 이전 실행에서 만든 다른 클래스 객체이다. 개발 중에는 `register(..., force=True)`로 덮어쓰거나, 같은 `__module__`·`__qualname__`이면 덮어쓰게 허용하는 방법이 있다. timm은 중복 이름에 경고만 내고 덮어쓰며, mmengine은 `force=True`가 아니면 `KeyError`를 낸다.

## 5. 실제 라이브러리의 레지스트리

### 5.1 torchvision: 함수 데코레이터

torchvision 0.14부터 `get_model`, `list_models`가 공개 API이다. 구현은 `torchvision/models/_api.py`에 있고, 모듈 전역 dict `BUILTIN_MODELS`와 데코레이터 `register_model`로 이루어진다. 등록 대상은 클래스가 아니라 빌더 함수(`resnet50()`)이다.

```python
# 07_real_libs.py (앞부분)
import torchvision
from torchvision.models import get_model, list_models, get_model_builder
from torchvision.models._api import BUILTIN_MODELS, register_model

print("torchvision", torchvision.__version__, "등록 모델 수:", len(BUILTIN_MODELS))
print("resnet*:", list_models(include="resnet*"))
fn = get_model_builder("ResNet50")      # 이름을 소문자로 바꿔 찾는다
print("builder:", fn.__module__, fn.__name__)
m = get_model("resnet50", weights=None, num_classes=10)
print(type(m).__name__, m.fc)
try:
    @register_model()
    def resnet50(**kw): ...
except ValueError as e:
    print("ValueError ->", e)
```

```text
torchvision 0.26.0+cu128 등록 모델 수: 121
resnet*: ['resnet101', 'resnet152', 'resnet18', 'resnet34', 'resnet50']
builder: torchvision.models.resnet resnet50
ResNet Linear(in_features=2048, out_features=10, bias=True)
ValueError -> An entry is already registered under the name 'resnet50'.
```

`get_model_builder`는 이름을 `name.lower()`로 바꿔 찾는다. 중복 등록은 `ValueError`이다. `list_models(include=...)`는 `fnmatch` 와일드카드를 쓴다. 3장의 `Registry`와 구조가 같다.

### 5.2 torch._dynamo: 지연 import와 entry points

`torch.compile(backend="inductor")`에 넘긴 문자열도 레지스트리에서 찾는다. `torch/_dynamo/backends/registry.py`의 `register_backend`는 데코레이터이고, 이름 → 함수(`_COMPILER_FNS`)와 이름 → entry point(`_BACKENDS`) 두 dict를 관리한다. 중복은 `assert name not in _COMPILER_FNS`로 막는다.

```python
# 07_real_libs.py (뒷부분)
import torch._dynamo.backends.registry as reg
print("\n_dynamo 첫 상태  :", sorted(reg._BACKENDS))
import torch
print("list_backends()  :", torch._dynamo.list_backends())
print("debug 포함 개수  :", len(torch._dynamo.list_backends(exclude_tags=())))
```

```text
_dynamo 첫 상태  : []
list_backends()  : ['cudagraphs', 'inductor', 'openxla', 'tvm']
debug 포함 개수  : 23
```

처음에는 비어 있다가 `list_backends()`가 `_lazy_import()`를 불러 23개가 된다. 기본 목록은 `debug`·`experimental` 태그를 붙여 등록한 백엔드를 뺀 4개이다. 태그는 `register_debug_backend = functools.partial(register_backend, tags=("debug",))`처럼 데코레이터 인자로 붙인다. 외부 패키지는 `_discover_entrypoint_backends()`가 `entry_points(group="torch_dynamo_backends")`로 찾고, 실제 함수는 `lookup_backend`에서 처음 쓰일 때 `entry_point.load()`로 불러온다.

### 5.3 timm, mmengine, Transformers

세 라이브러리는 설치하지 않았고 GitHub의 main 브랜치 소스(2026-12-19 기준)를 읽었다.

| 라이브러리 | 등록 방식 | 중복 이름 | 모듈을 불러오는 방식 | 소스 |
|---|---|---|---|---|
| torchvision | `@register_model()` 함수 데코레이터 | `ValueError` | `models/__init__.py`에서 전부 import | `torchvision/models/_api.py` |
| torch._dynamo | `@register_backend` 함수 데코레이터 | `assert` | 첫 조회 때 `import_submodule` + entry points | `torch/_dynamo/backends/registry.py` |
| timm | `@register_model` 함수 데코레이터 | 경고 후 덮어씀 | `timm.models` 패키지 import | `timm/models/_registry.py` |
| mmengine | `Registry.register_module()` 데코레이터 | `KeyError` (`force=True`면 허용) | `get()` 안에서 `locations` 지연 import | `mmengine/registry/registry.py` |
| Transformers | 이름 문자열 매핑 + `AutoModel.register()` | `ValueError` (`exist_ok=True`면 허용) | 키에 접근할 때 `importlib.import_module` | `transformers/models/auto/auto_factory.py` |

- timm의 `register_model`은 `fn.__name__`을 키로 `_model_entrypoints`에 함수를 넣는다. 모듈 이름, 사전학습 설정(`default_cfgs`), 태그 목록도 함께 기록한다. `create_model("resnet50.a1_in1k")`의 `.a1_in1k`는 사전학습 태그이다. `split_model_name_tag()`가 `split('.', 1)`로 떼어 낸 뒤 `model_entrypoint()`가 아키텍처 이름으로 함수를 찾는다.
- mmengine의 `Registry`는 `parent`와 `scope`로 계층을 만든다. `get("mmdet.ResNet")`처럼 범위가 붙은 이름은 다른 패키지의 레지스트리로 넘어간다. `build_from_cfg()`는 `cfg`를 복사하고 `type`을 꺼내 `registry.get()`으로 찾은 뒤 나머지 키를 생성자에 넘긴다. `type`에 문자열 대신 클래스를 직접 넣어도 된다.
- Transformers는 데코레이터를 쓰지 않는다. `modeling_auto.py`의 `MODEL_MAPPING_NAMES`는 `("clip", "CLIPModel")` 같은 문자열 쌍의 `OrderedDict`이다. `_LazyAutoMapping.__getitem__`은 config 클래스로 `model_type`을 찾고, 그때 처음 `transformers.models.<model_type>` 모듈을 import 해서 클래스를 꺼낸다. 수백 개 모델 파일을 `import transformers` 시점에 불러오지 않으려는 설계이다. 4.1절의 import 문제를 이름표만 미리 적어 두는 방식으로 풀었다. 사용자 모델은 `AutoConfig.register("my-model", MyConfig)`와 `AutoModel.register(MyConfig, MyModel)`로 `_extra_content`에 추가한다.

다섯 라이브러리 모두 메타클래스 레지스트리를 쓰지 않는다. 함수를 등록해야 하거나(빌더 함수), import 시점을 통제해야 하기 때문으로 보인다. 둘 다 메타클래스로는 풀리지 않는 요구이다.

## 6. 체크리스트

- 클래스만 등록하고 상속 구조가 정해져 있으면 `__init_subclass__`를 쓴다. 중간 추상 클래스는 `name` 인자가 없을 때 건너뛴다.
- 함수도 등록하거나 외부 클래스를 감싸야 하면 데코레이터를 쓴다.
- 메타클래스는 네임스페이스나 `isinstance` 동작을 바꿔야 할 때만 쓴다. 쓰면 `ABC`, `torch.Tensor`(`_TensorMeta`)와 섞을 때 조합 메타클래스가 필요하다.
- 등록 코드가 든 모듈이 반드시 import 되게 한다. 패키지 `__init__.py`에서 나열하거나, 하위 모듈을 순회하거나, 외부 플러그인은 entry points로 찾는다.
- 모델이 많으면 Transformers·dynamo처럼 이름표만 먼저 등록하고 실제 import는 첫 조회 때 한다.
- 중복 이름은 오류로 막는다. 노트북·reload용으로 `force` 옵션을 둔다.
- config의 오타 키는 `inspect.signature`로 잡는다. 없는 이름에는 비슷한 이름 힌트를 준다.
- 체크포인트에는 모델 객체 대신 `state_dict`와 레지스트리 config를 넣는다.

## 7. 정리

레지스트리는 "이름 → 클래스(또는 함수)" dict와 그 dict를 채우는 훅으로 이루어진다. 클래스 생성 과정에서 메타클래스 `__new__`, `type.__new__` 안의 `__init_subclass__`, 정의 후의 데코레이터가 모두 등록 위치가 될 수 있다. 정의 비용 차이는 클래스당 µs 단위라 선택 기준이 되지 못한다. 기준은 함수 등록 여부와 메타클래스 충돌이고, 이 둘 때문에 실무 라이브러리는 데코레이터나 `__init_subclass__`를 쓴다. 가장 흔한 버그는 방식과 무관하게 "등록 코드가 든 모듈을 import 하지 않음"이다.

다음 글 [asyncio 이벤트 루프와 추론 서버]({% post_url 2025-03-20-python-asyncio-inference-server %})는 레지스트리로 만든 모델을 서버에서 돌릴 때 이벤트 루프가 막히는 문제를 다룬다.

## 참고 자료

- [Python Data model: Customizing class creation](https://docs.python.org/3/reference/datamodel.html#customizing-class-creation)
- [PEP 487: Simpler customisation of class creation](https://peps.python.org/pep-0487/)
- [PEP 3115: Metaclasses in Python 3000](https://peps.python.org/pep-3115/)
- [Python Packaging User Guide: Creating and discovering plugins](https://packaging.python.org/en/latest/guides/creating-and-discovering-plugins/)
- [importlib.metadata: Entry points](https://docs.python.org/3/library/importlib.metadata.html#entry-points)
- [CPython `Objects/typeobject.c`](https://github.com/python/cpython/blob/main/Objects/typeobject.c)
- [PyTorch `torch/_dynamo/backends/registry.py`](https://github.com/pytorch/pytorch/blob/main/torch/_dynamo/backends/registry.py)
- [PyTorch `torch/nn/parameter.py`](https://github.com/pytorch/pytorch/blob/main/torch/nn/parameter.py)
- [PyTorch `torch.load` 문서 (weights_only)](https://docs.pytorch.org/docs/stable/generated/torch.load.html)
- [torchvision `torchvision/models/_api.py`](https://github.com/pytorch/vision/blob/main/torchvision/models/_api.py)
- [timm `timm/models/_registry.py`](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/_registry.py)
- [mmengine `mmengine/registry/registry.py`](https://github.com/open-mmlab/mmengine/blob/main/mmengine/registry/registry.py)
- [mmengine `mmengine/registry/build_functions.py`](https://github.com/open-mmlab/mmengine/blob/main/mmengine/registry/build_functions.py)
- [Transformers `models/auto/auto_factory.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/auto/auto_factory.py)
- [Transformers `models/auto/modeling_auto.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/auto/modeling_auto.py)
