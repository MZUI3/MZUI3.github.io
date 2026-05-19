---
title: "[Python] C 확장, Cython, pybind11 비교: 파이썬 루프를 C++로 옮기기"
date: 2025-03-22 13:04:00 +0900
last_modified_at: 2026-03-27 23:16:00 +0900
categories: [Python, Internals]
tags: [python, cython, pybind11, c-extension, cpython, gil, nms, performance]
description: "벡터화가 어려운 NMS 루프를 CPython C API, Cython, pybind11로 각각 옮기고 코드량·빌드·속도·호출 오버헤드·GIL 해제 효과를 같은 조건에서 비교한다."
---

> - **먼저 읽을 글**: [파이썬 코드 프로파일링]({% post_url 2025-03-27-python-profiling-tools %}), [GIL과 free-threaded 빌드]({% post_url 2025-03-04-python-gil-free-threading %})
> - **다루는 API**: `PyArg_ParseTuple`, `PyObject_GetBuffer`, `Py_BEGIN_ALLOW_THREADS`, Cython 메모리뷰·`nogil`·`cython -a`, `py::array_t`, `py::gil_scoped_release`
{: .prompt-tip }

> 검출 모델의 후처리를 프로파일링했더니 시간의 대부분이 순수 Python으로 짠 NMS 이중 루프에 있었다. 앞의 상자가 뒤의 상자를 지우는 순서 의존 때문에 NumPy로 통째로 벡터화하기도 어렵다. 이 루프를 C나 C++로 옮기는 방법은 여럿이다. CPython C API를 직접 쓸지, Cython으로 쓸지, pybind11로 쓸지 정하려면 코드량·빌드·속도·호출 비용을 같은 예제로 재 봐야 한다.

## 1. 예제: 순수 Python NMS

비교 대상은 greedy NMS(non-maximum suppression)이다. 점수 내림차순으로 정렬된 상자를 앞에서부터 보면서, 살아남은 상자와 IoU가 임계값보다 큰 뒤쪽 상자를 지운다. `i`번째 상자가 살아남는지는 그 앞의 결정에 달려 있으므로 바깥 루프는 순서대로 돌아야 한다.

```python
# src/nms_py.py
def nms(boxes, thr):
    n = len(boxes)
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
    suppressed = [False] * n
    keep = []
    for i in range(n):
        if suppressed[i]:
            continue
        keep.append(i)
        x1, y1, x2, y2 = boxes[i]
        ai = areas[i]
        for j in range(i + 1, n):
            if suppressed[j]:
                continue
            bx1, by1, bx2, by2 = boxes[j]
            w = min(x2, bx2) - max(x1, bx1)
            h = min(y2, by2) - max(y1, by1)
            if w <= 0 or h <= 0:
                continue
            inter = w * h
            if inter / (ai + areas[j] - inter) > thr:
                suppressed[j] = True
    return keep


def noop():
    pass
```

`noop`은 7.3절에서 함수 호출 자체의 비용을 잴 때 쓴다. 입력 데이터는 객체 `N/10`개 주변에 상자 `N`개를 흩뿌려 만든다. 한 객체에 상자 10개 정도가 겹치므로 실제 검출기 출력과 비슷하게 상자가 많이 지워진다.

```python
# common.py (발췌)
def make_boxes(n, seed=0):
    """객체 n/10개 주변에 흩어진 검출 상자 n개. 점수 내림차순으로 정렬해 돌려준다."""
    rng = np.random.default_rng(seed)
    k = max(1, n // 10)
    centers = rng.uniform(100, 900, size=(k, 2))
    sizes = rng.uniform(20, 200, size=(k, 2))
    idx = rng.integers(0, k, size=n)
    c = centers[idx] + rng.normal(0, 10, size=(n, 2))
    s = sizes[idx] * rng.uniform(0.8, 1.2, size=(n, 2))
    boxes = np.concatenate([c - s / 2, c + s / 2], axis=1).astype(np.float32)
    scores = rng.random(n).astype(np.float32)
    order = np.argsort(-scores, kind="stable")
    return np.ascontiguousarray(boxes[order]), scores[order]
```

참고용으로 두 구현을 더 둔다. 하나는 바깥 루프만 Python이고 안쪽 IoU 계산을 NumPy로 벡터화한 판(`nms_numpy`)이다. 다른 하나는 PyTorch 생태계에 이미 있는 C++ 구현 `torchvision.ops.nms`이다.

세 확장 모듈의 계약은 같다. 입력은 float32 `(N, 4)` C 연속 배열과 임계값이고, 출력은 남긴 상자의 인덱스이다. IoU는 세 구현 모두 double로 계산해 Python 판과 결과를 맞춘다.

## 2. 경계를 넘는 네 단계

C로 쓴 함수를 Python에서 부르면 같은 일이 네 단계로 일어난다. 세 도구는 이 네 단계를 누가 쓰느냐가 다르다.

![Python과 C 경계를 넘는 네 단계](/assets/img/posts/python-c-extension-cython-pybind11/boundary.webp)
_그림 1. 확장 함수 호출의 네 단계와 도구별 해당 코드. C API는 네 단계를 모두 손으로 쓰고, Cython과 pybind11은 ①②④를 생성 코드나 템플릿이 대신한다. (출처: 직접 작성)_

1. 인자 꺼내기: Python 객체(`float`)를 C 값(`double`)으로 바꾼다.
2. 배열 버퍼 얻기: NumPy 배열의 메모리 주소·모양·dtype을 버퍼 프로토콜(PEP 3118)로 받는다. 복사는 없다.
3. GIL을 풀고 계산: 루프가 Python 객체를 건드리지 않으면 GIL을 놓을 수 있다. 그동안 다른 Python 스레드가 돈다.
4. 결과 객체 만들기: C 배열을 Python 리스트나 NumPy 배열로 돌려준다.

큰 입력에서는 3단계가 시간을 거의 다 쓴다. 작은 입력에서는 ①②④의 고정 비용이 드러난다. 7.3절에서 이 고정 비용을 따로 잰다.

## 3. CPython C API로 직접 쓰기

C API 판은 네 단계를 모두 직접 쓴다. 코드가 가장 길지만 무슨 일이 일어나는지 숨김없이 보인다.

```c
// src/nms_capi.c
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdlib.h>
#include <string.h>

/* nms(boxes, thr) -> list[int]
   boxes: float32 (N, 4) C-contiguous 버퍼(점수 내림차순 정렬) */
static PyObject *nms(PyObject *self, PyObject *args)
{
    PyObject *obj;
    double thr;
    if (!PyArg_ParseTuple(args, "Od", &obj, &thr))
        return NULL;

    Py_buffer view;
    if (PyObject_GetBuffer(obj, &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0)
        return NULL;
    if (view.ndim != 2 || view.shape[1] != 4 || strcmp(view.format, "f") != 0) {
        PyErr_SetString(PyExc_ValueError, "boxes must be a C-contiguous float32 (N, 4) buffer");
        PyBuffer_Release(&view);
        return NULL;
    }

    const Py_ssize_t n = view.shape[0];
    const float *b = (const float *)view.buf;
    double *areas = malloc(sizeof(double) * (n + 1));
    char *sup = calloc(n + 1, 1);
    Py_ssize_t *keep = malloc(sizeof(Py_ssize_t) * (n + 1));
    if (!areas || !sup || !keep) {
        free(areas); free(sup); free(keep);
        PyBuffer_Release(&view);
        return PyErr_NoMemory();
    }

    Py_ssize_t nk = 0;
    Py_BEGIN_ALLOW_THREADS  /* 여기서부터 Python 객체를 건드리지 않는다 */
    for (Py_ssize_t i = 0; i < n; i++) {
        const float *p = b + 4 * i;
        areas[i] = ((double)p[2] - p[0]) * ((double)p[3] - p[1]);
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        if (sup[i]) continue;
        keep[nk++] = i;
        const float *p = b + 4 * i;
        for (Py_ssize_t j = i + 1; j < n; j++) {
            if (sup[j]) continue;
            const float *q = b + 4 * j;
            double w = (double)(p[2] < q[2] ? p[2] : q[2]) - (p[0] > q[0] ? p[0] : q[0]);
            double h = (double)(p[3] < q[3] ? p[3] : q[3]) - (p[1] > q[1] ? p[1] : q[1]);
            if (w <= 0 || h <= 0) continue;
            double inter = w * h;
            if (inter / (areas[i] + areas[j] - inter) > thr) sup[j] = 1;
        }
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&view);

    PyObject *out = PyList_New(nk);
    for (Py_ssize_t k = 0; out && k < nk; k++) {
        PyObject *v = PyLong_FromSsize_t(keep[k]);
        if (!v) { Py_CLEAR(out); break; }
        PyList_SET_ITEM(out, k, v);  /* 참조를 훔친다: v를 DECREF 하지 않는다 */
    }
    free(areas); free(sup); free(keep);
    return out;
}

static PyObject *noop(PyObject *self, PyObject *unused)
{
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"nms", nms, METH_VARARGS, "Greedy NMS on score-sorted float32 (N, 4) boxes."},
    {"noop", noop, METH_NOARGS, "Do nothing."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "nms_capi", NULL, -1, methods
};

PyMODINIT_FUNC PyInit_nms_capi(void)
{
    return PyModule_Create(&moduledef);
}
```

손으로 챙겨야 하는 규칙이 코드 곳곳에 있다.

- `PyArg_ParseTuple`의 형식 문자열 `"Od"`는 첫 인자를 객체 그대로(`O`), 둘째를 `double`(`d`)로 꺼낸다. 형식이 안 맞으면 예외를 설정하고 0을 돌려준다. 함수는 `NULL`을 돌려주기만 하면 된다.
- `PyObject_GetBuffer`로 얻은 버퍼는 모든 반환 경로에서 `PyBuffer_Release`로 돌려준다. 오류 경로 하나에서 빠뜨려도 원본 배열이 버퍼를 내보낸 상태로 남는다. NumPy는 그런 배열의 `resize`를 거부한다.
- `PyBUF_FORMAT`을 요청해야 `view.format`이 채워진다. dtype 검사를 빼면 float64 배열을 float32로 읽는 버그가 조용히 생긴다.
- `Py_BEGIN_ALLOW_THREADS`와 `Py_END_ALLOW_THREADS` 사이에서는 Python 객체를 만들거나 참조 카운트를 바꾸지 않는다. 결과 리스트는 GIL을 다시 잡은 뒤에 만든다.
- `PyList_SET_ITEM`은 넘겨받은 참조를 "훔친다". `v`를 넣은 뒤 `Py_DECREF(v)`를 하면 리스트가 해제된 객체를 가리킨다. 반대로 `PyList_Append`는 참조를 훔치지 않으므로 넣은 뒤 `Py_DECREF`가 필요하다. 이 규칙은 함수마다 다르다. 문서의 "Return value: New reference", "steals a reference" 표기를 확인해야 한다.

## 4. Cython

### 4.1 Python 코드를 그대로 컴파일하기

Cython은 Python 문법 파일(.pyx)을 C 코드로 번역한다. 1장의 `nms_py.py`를 확장자만 `.pyx`로 바꿔 컴파일해도 동작한다. 이 판을 "Cython(타입 없음)"이라 부른다. 변수가 모두 Python 객체이므로 `min`, `-`, `boxes[j]` 같은 연산이 C API 호출(`PyNumber_Subtract`, `PyObject_GetItem` 등)로 바뀐다. 인터프리터의 바이트코드 해석 비용만 빠진다.

`cython -a`(setuptools에서는 `cythonize(..., annotate=True)`)는 줄마다 생성된 C 코드가 Python C API를 얼마나 부르는지 점수로 매긴 HTML을 만든다. 노란색이 진한 줄일수록 점수가 높다. 아래 그림은 HTML의 `score-N` 클래스를 읽어 막대로 다시 그린 것이다.

![cython -a 줄별 점수 비교](/assets/img/posts/python-c-extension-cython-pybind11/cython-annotate.webp)
_그림 2. `cython -a` 줄별 점수. 왼쪽은 Python 코드를 그대로 컴파일한 판으로 루프 본문 전체가 Python 객체 연산이다. 오른쪽은 타입을 선언한 판으로 `with nogil:` 아래 줄(14~31행)이 모두 0점이다. (출처: 직접 작성)_

```text
nms_cy_untyped: 줄 30개, 점수>0 22줄, 점수 합 463
    13 score=  62 x1, y1, x2, y2 = boxes[i]
    15 score=  36 for j in range(i + 1, n):
    18 score=  62 bx1, by1, bx2, by2 = boxes[j]
    19 score=  21 w = min(x2, bx2) - max(x1, bx1)
...
nms_cy: 줄 36개, 점수>0 10줄, 점수 합 218
     5 score=  57 def nms(const float[:, ::1] boxes, double thr):
     9 score=  35 keep_arr = np.empty(n, dtype=np.int64)
    10 score=  38 cdef double[::1] areas = np.empty(n, dtype=np.float64)
    11 score=  38 cdef unsigned char[::1] sup = np.zeros(n, dtype=np.uint8)
    12 score=   2 cdef long long[::1] keep = keep_arr
    13 score=  14 with nogil:
    32 score=   3 return keep_arr[:nk]
    35 score=  15 def noop():
```

(위 출력은 `analyze.py`가 HTML을 읽어 찍은 것이고, 타입 없는 판은 22줄 가운데 4줄만 남기고 `...`로 줄였다.)

타입을 선언한 판에서 남은 점수는 함수 진입(인자 변환·메모리뷰 획득)과 NumPy 배열 할당 줄에만 있다. 이 줄들은 호출마다 한 번씩만 돈다. 루프 안의 줄이 0점이면 루프는 순수 C로 번역된 것이다.

### 4.2 타입 선언, 메모리뷰, nogil

```cython
# src/nms_cy.pyx
# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
import numpy as np


def nms(const float[:, ::1] boxes, double thr):
    cdef Py_ssize_t n = boxes.shape[0]
    cdef Py_ssize_t i, j, nk = 0
    cdef double ix1, iy1, ix2, iy2, w, h, inter
    keep_arr = np.empty(n, dtype=np.int64)
    cdef double[::1] areas = np.empty(n, dtype=np.float64)
    cdef unsigned char[::1] sup = np.zeros(n, dtype=np.uint8)
    cdef long long[::1] keep = keep_arr
    with nogil:
        for i in range(n):
            areas[i] = (<double>boxes[i, 2] - boxes[i, 0]) * (<double>boxes[i, 3] - boxes[i, 1])
        for i in range(n):
            if sup[i]:
                continue
            keep[nk] = i
            nk += 1
            ix1 = boxes[i, 0]; iy1 = boxes[i, 1]; ix2 = boxes[i, 2]; iy2 = boxes[i, 3]
            for j in range(i + 1, n):
                if sup[j]:
                    continue
                w = min(ix2, <double>boxes[j, 2]) - max(ix1, <double>boxes[j, 0])
                h = min(iy2, <double>boxes[j, 3]) - max(iy1, <double>boxes[j, 1])
                if w <= 0 or h <= 0:
                    continue
                inter = w * h
                if inter / (areas[i] + areas[j] - inter) > thr:
                    sup[j] = 1
    return keep_arr[:nk]


def noop():
    pass
```

- `const float[:, ::1]`은 typed memoryview이다. 함수에 들어올 때 버퍼 프로토콜로 버퍼를 얻고 나갈 때 자동으로 해제한다. `::1`은 마지막 축이 연속이라는 선언이다. dtype이나 연속성이 다르면 진입 시점에 `ValueError`가 난다. `const`를 붙여야 읽기 전용 배열도 받는다.
- 첫 줄의 지시어가 경계 검사(`boundscheck`)와 음수 인덱스 처리(`wraparound`)를 끈다. 켜 두면 인덱싱마다 비교 분기가 들어간다.
- `with nogil:` 블록 안에서는 Python 객체를 쓸 수 없다. 컴파일러가 이를 검사하므로 C API의 `Py_BEGIN_ALLOW_THREADS` 구간보다 실수할 여지가 작다. 블록 안에서 `np.empty`를 부르면 컴파일 오류가 난다.
- `min`, `max`는 인자가 C 타입이면 C 비교식으로 번역된다(그림 2의 25·26행이 0점).
- 결과는 NumPy 배열을 먼저 만들고 메모리뷰로 채운 뒤 슬라이스로 돌려준다. 참조 카운트는 Cython이 관리한다.

## 5. pybind11

pybind11은 C++ 템플릿으로 바인딩을 만드는 헤더 전용 라이브러리이다. 계산 본체는 Python을 전혀 모르는 C++ 함수로 두고, 바인딩 함수에서 타입 변환만 한다.

```cpp
// src/nms_pb.cpp
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Boxes = py::array_t<float, py::array::c_style | py::array::forcecast>;

// GIL과 무관한 순수 C++ 본체
static std::vector<int64_t> nms_core(const float *b, int64_t n, double thr)
{
    std::vector<double> areas(n);
    std::vector<uint8_t> sup(n, 0);
    std::vector<int64_t> keep;
    for (int64_t i = 0; i < n; ++i)
        areas[i] = (double(b[4 * i + 2]) - b[4 * i]) * (double(b[4 * i + 3]) - b[4 * i + 1]);
    for (int64_t i = 0; i < n; ++i) {
        if (sup[i]) continue;
        keep.push_back(i);
        const float *p = b + 4 * i;
        for (int64_t j = i + 1; j < n; ++j) {
            if (sup[j]) continue;
            const float *q = b + 4 * j;
            double w = double(std::min(p[2], q[2])) - std::max(p[0], q[0]);
            double h = double(std::min(p[3], q[3])) - std::max(p[1], q[1]);
            if (w <= 0 || h <= 0) continue;
            double inter = w * h;
            if (inter / (areas[i] + areas[j] - inter) > thr) sup[j] = 1;
        }
    }
    return keep;
}

template <bool ReleaseGIL>
static py::array_t<int64_t> nms(Boxes boxes, double thr)
{
    if (boxes.ndim() != 2 || boxes.shape(1) != 4)
        throw std::invalid_argument("boxes must be (N, 4)");
    const float *b = boxes.data();
    const int64_t n = boxes.shape(0);
    std::vector<int64_t> keep;
    if constexpr (ReleaseGIL) {
        py::gil_scoped_release release;  // 블록을 나가면 소멸자가 GIL을 다시 잡는다
        keep = nms_core(b, n, thr);
    } else {
        keep = nms_core(b, n, thr);
    }
    return py::array_t<int64_t>(keep.size(), keep.data());  // 결과를 복사한 새 배열
}

PYBIND11_MODULE(nms_pb, m)
{
    m.def("nms", &nms<true>, py::arg("boxes"), py::arg("thr"));
    m.def("nms_hold_gil", &nms<false>, py::arg("boxes"), py::arg("thr"));
    m.def("noop", []() {});
}
```

- `py::array_t<float, c_style | forcecast>`는 인자로 들어온 객체를 float32 C 연속 배열로 받는다. 이미 맞는 배열이면 복사 없이 버퍼만 빌린다. `forcecast`가 있으면 float64 배열이나 리스트도 받아서 새 배열로 변환한다. 편하지만 조용히 복사가 일어난다(8.1절).
- `py::gil_scoped_release`는 RAII 객체이다. 생성자에서 GIL을 놓고 소멸자에서 다시 잡는다. 예외가 나도 GIL이 복구된다. 비교 실험에 쓰려고 GIL을 놓지 않는 `nms_hold_gil`도 같은 템플릿에서 만든다.
- C++ 예외(`std::invalid_argument`)는 pybind11이 Python 예외(`ValueError`)로 바꿔 준다. 오류 경로마다 `NULL`을 돌려주는 C API 방식보다 정리 코드가 적다. 메모리는 `std::vector`가 관리하므로 `free`가 없다.

## 6. 빌드와 정확성 확인

### 6.1 setuptools 하나로 세 모듈 빌드

세 방식 모두 setuptools `build_ext`로 빌드한다. 다른 점은 Extension 객체를 만드는 방법뿐이다.

```python
# setup.py
"""python setup.py build_ext --inplace  (EXT=capi|cy|pb 로 하나만 빌드할 수 있다)"""
import os
from setuptools import Extension, setup

which = os.environ.get("EXT", "capi,cy,pb").split(",")
exts = []
if "capi" in which:
    exts.append(Extension("nms_capi", ["src/nms_capi.c"]))
if "cy" in which:
    from Cython.Build import cythonize
    exts += cythonize(
        [Extension("nms_cy", ["src/nms_cy.pyx"]),
         Extension("nms_cy_untyped", ["src/nms_cy_untyped.pyx"]),
         Extension("nms_cy_ptr", ["src/nms_cy_ptr.pyx"])],
        annotate=True,
        compiler_directives={"language_level": 3},
    )
if "pb" in which:
    from pybind11.setup_helpers import Pybind11Extension
    exts.append(Pybind11Extension("nms_pb", ["src/nms_pb.cpp"], cxx_std=17))

setup(name="nms_ext", ext_modules=exts)
```

- C API: 표준 `Extension`이면 된다. 추가 의존성이 없다.
- Cython: `cythonize`가 .pyx를 .c로 번역한 뒤 일반 Extension으로 넘긴다. 빌드할 때 Cython 패키지가 필요하다. 배포용 sdist에 생성된 .c를 같이 넣으면 사용자 쪽에서는 Cython이 없어도 된다.
- pybind11: `Pybind11Extension`이 pybind11 헤더 경로와 C++ 표준 플래그를 넣어 준다. 헤더 전용이라 런타임 의존성은 없다.

이 환경(Visual Studio 18 Insiders)에서는 setuptools가 MSVC를 찾지 못해 첫 빌드가 실패했다.

```text
building 'nms_capi' extension
error: Unable to find a compatible Visual Studio installation.
```

`vcvars64.bat`으로 MSVC 환경 변수를 이미 넣은 셸이라면 `DISTUTILS_USE_SDK=1`을 설정해 setuptools가 자체 탐지 대신 현재 환경의 `cl.exe`를 쓰게 할 수 있다.

```bash
export DISTUTILS_USE_SDK=1 MSSdk=1
python setup.py build_ext --inplace
```

### 6.2 결과가 같은지 확인

```python
# check.py (import 줄은 줄였다)
for n in (0, 1, 10, 1000, 3000):
    b, s = make_boxes(n)
    ref = nms_py.nms(b.tolist(), 0.5)
    outs = {
        "cython(무타입)": list(nms_cy_untyped.nms(b.tolist(), 0.5)),
        "numpy": nms_numpy(b, 0.5),
        "C API": nms_capi.nms(b, 0.5),
        "Cython": nms_cy.nms(b, 0.5).tolist(),
        "pybind11": nms_pb.nms(b, 0.5).tolist(),
        "torchvision": torchvision.ops.nms(torch.from_numpy(b), torch.from_numpy(s), 0.5).tolist(),
    }
    print(f"N={n:5d} keep={len(ref):4d}", {k: v == ref for k, v in outs.items()})
print(type(nms_capi.nms(b, 0.5)), type(nms_cy.nms(b, 0.5)), nms_cy.nms(b, 0.5).dtype, nms_pb.nms(b, 0.5).dtype)
```

```text
N=    0 keep=   0 {'cython(무타입)': True, 'numpy': True, 'C API': True, 'Cython': True, 'pybind11': True, 'torchvision': True}
N=    1 keep=   1 {'cython(무타입)': True, 'numpy': True, 'C API': True, 'Cython': True, 'pybind11': True, 'torchvision': True}
N=   10 keep=   6 {'cython(무타입)': True, 'numpy': True, 'C API': True, 'Cython': True, 'pybind11': True, 'torchvision': True}
N= 1000 keep= 209 {'cython(무타입)': True, 'numpy': True, 'C API': True, 'Cython': True, 'pybind11': True, 'torchvision': True}
N= 3000 keep= 648 {'cython(무타입)': True, 'numpy': True, 'C API': True, 'Cython': True, 'pybind11': True, 'torchvision': True}
<class 'list'> <class 'numpy.ndarray'> int64 int64
```

여섯 구현이 모든 크기에서 같은 인덱스를 낸다. 반환형은 C API만 `list`이고 Cython·pybind11은 int64 NumPy 배열이다.

## 7. 측정

### 7.1 크기별 시간

조건은 다음과 같다. CPU 1스레드(`torch.set_num_threads(1)`), IoU 임계값 0.5, 입력은 1장의 `make_boxes(N)`이다. 워밍업 1회 뒤 0.3초 이상, 최소 5회(최대 200회) 반복해 중앙값을 적는다. N=10000의 Python과 Cython(타입 없음)만 3회 반복했다. Python 판에는 미리 `tolist()`로 바꾼 리스트를 넣고 변환 시간은 뺐다. torchvision은 점수 정렬을 함수 안에서 하므로 그 시간이 포함된다.

```python
# bench_size.py (발췌)
fns = {
    "Python": lambda: nms_py.nms(bl, THR),
    "Cython(타입 없음)": lambda: nms_cy_untyped.nms(bl, THR),
    "numpy 반벡터화": lambda: nms_numpy(b, THR),
    "C API": lambda: nms_capi.nms(b, THR),
    "Cython": lambda: nms_cy.nms(b, THR),
    "pybind11": lambda: nms_pb.nms(b, THR),
    "torchvision": lambda: torchvision.ops.nms(tb, ts, THR),
}
```

```text
N=  1000 Python                 29.546 ms  (runs=10)
N=  1000 Cython(타입 없음)           7.091 ms  (runs=37)
N=  1000 numpy 반벡터화              4.410 ms  (runs=62)
N=  1000 C API                   0.513 ms  (runs=200)
N=  1000 Cython                  0.981 ms  (runs=200)
N=  1000 pybind11                0.658 ms  (runs=200)
N=  1000 torchvision             0.360 ms  (runs=200)
N=  3000 Python                266.904 ms  (runs=5)
N=  3000 Cython(타입 없음)          74.360 ms  (runs=5)
N=  3000 numpy 반벡터화             23.497 ms  (runs=15)
N=  3000 C API                   4.683 ms  (runs=65)
N=  3000 Cython                  9.458 ms  (runs=32)
N=  3000 pybind11                5.579 ms  (runs=55)
N=  3000 torchvision             2.541 ms  (runs=119)
...
```

(출력은 N=1000·3000만 남기고 줄였다. 전체 값은 아래 표에 있다.)

| N | Python | Cython(타입 없음) | NumPy 반벡터화 | C API | Cython | pybind11 | torchvision |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.425 ms | 0.089 ms (×4.8) | 0.234 ms (×1.8) | **0.0018 ms (×236)** | 0.0043 ms (×99) | 0.0033 ms (×129) | 0.039 ms (×11) |
| 300 | 2.66 ms | 0.749 ms (×3.6) | 0.819 ms (×3.3) | **0.0117 ms (×228)** | 0.0239 ms (×111) | 0.0172 ms (×155) | 0.053 ms (×50) |
| 1000 | 29.5 ms | 7.09 ms (×4.2) | 4.41 ms (×6.7) | 0.513 ms (×58) | 0.981 ms (×30) | 0.658 ms (×45) | **0.360 ms (×82)** |
| 3000 | 267 ms | 74.4 ms (×3.6) | 23.5 ms (×11) | 4.68 ms (×57) | 9.46 ms (×28) | 5.58 ms (×48) | **2.54 ms (×105)** |
| 10000 | 2890 ms | 699 ms (×4.1) | 78.4 ms (×37) | 36.0 ms (×80) | 75.7 ms (×38) | 45.5 ms (×64) | **22.8 ms (×127)** |

괄호 안은 같은 N의 Python 대비 속도 배수이다.

![크기별 NMS 시간](/assets/img/posts/python-c-extension-cython-pybind11/time-vs-n.webp)
_그림 3. 상자 수에 따른 NMS 1회 시간(로그-로그). 세 확장은 Python보다 28~240배 빠르고, N이 작을 때는 torchvision의 고정 비용이 드러난다. (출처: 직접 작성)_

표에서 읽을 수 있는 점은 다섯 가지이다.

1. 세 확장 모두 Python보다 28배 이상 빠르다. 같은 알고리즘을 같은 순서로 도는데도 차이가 이만큼 난다. Python 판의 비용 대부분이 연산 자체가 아니라 객체 생성·타입 검사·바이트코드 해석에 들어가기 때문이다.
2. Python 코드를 Cython으로 그대로 컴파일하면 3.6~4.8배 빨라진다. 바이트코드 해석만 없어지고 객체 연산은 남기 때문이다(그림 2 왼쪽).
3. NumPy 반벡터화는 N이 커질수록 유리해진다. 안쪽 루프 길이가 길수록 NumPy 호출 한 번의 고정 비용이 묻힌다. N=10000에서는 메모리뷰 인덱싱으로 짠 Cython 판과 비슷하다.
4. 같은 루프를 옮겼는데도 C API(4.68 ms) < pybind11(5.58 ms) < Cython(9.46 ms) 순서로 차이가 난다(N=3000). Cython 판이 느린 원인은 7.2절에서 좁힌다.
5. torchvision은 N≥1000에서 가장 빠르다. `torchvision/csrc/ops/cpu/nms_kernel.cpp`를 보면 좌표를 x1·y1·x2·y2 네 개의 연속 배열로 따로 떼어 두고, 넓이와 IoU를 입력 dtype(여기서는 float32)으로 계산한다. 이 글의 세 구현은 `(N, 4)` 배열을 그대로 읽고 double로 계산한다. 하지만 N=100에서는 torchvision이 0.039 ms로 C API의 20배 이상 걸린다. 텐서 연산 디스패치와 내부 정렬의 고정 비용 때문이다(7.3절).

N=100~300에서는 C API가 Python의 230배 정도인데 N≥1000에서는 57~80배로 줄어든다. Python 쪽 시간은 상자 쌍 수에 비례해 늘었으므로 C 쪽이 상대적으로 느려진 것이다. 이 글에서는 원인을 따로 측정하지 않았다.

### 7.2 Cython이 C보다 느린 이유: 메모리뷰 인덱싱

`nms_cy.c`에서 `boxes[j, 2]` 한 번이 번역된 코드는 다음과 같다.

```c
__pyx_t_27 = ((double)(*((float const  *) ( /* dim=1 */ ((char *) (((float const  *) ( /* dim=0 */ (__pyx_v_boxes.data + __pyx_t_21 * __pyx_v_boxes.strides[0]) )) + __pyx_t_20)) ))));
```

`::1`로 마지막 축이 연속이라는 것은 알려 주었지만, 첫 축의 보폭은 메모리뷰 구조체의 `strides[0]` 필드에서 매번 읽는다. 루프 안에서 `sup[j] = 1`처럼 `unsigned char` 포인터로 쓰기가 일어나면, C 컴파일러는 char 쓰기가 어떤 메모리와도 겹칠 수 있다고 가정해야 한다. 그래서 `data`, `strides[0]`을 레지스터에 고정하지 못하고 다시 읽을 가능성이 있다. 이것은 글쓴이의 해석이며 어셈블리로 확인하지는 않았다.

해석을 확인하려고 루프 본체를 `cdef` 함수로 떼어 C 포인터만 넘기는 판(`nms_cy_ptr.pyx`)을 만들었다.

```cython
# src/nms_cy_ptr.pyx (지시어·import 줄은 nms_cy.pyx와 같아 줄였다)
cdef Py_ssize_t _nms(const float* b, Py_ssize_t n, double thr,
                     double* areas, unsigned char* sup, long long* keep) noexcept nogil:
    cdef Py_ssize_t i, j, nk = 0
    cdef const float* p
    cdef const float* q
    cdef double w, h, inter
    for i in range(n):
        areas[i] = (<double>b[4*i+2] - b[4*i]) * (<double>b[4*i+3] - b[4*i+1])
    for i in range(n):
        if sup[i]:
            continue
        keep[nk] = i
        nk += 1
        p = b + 4 * i
        for j in range(i + 1, n):
            if sup[j]:
                continue
            q = b + 4 * j
            w = min(p[2], q[2]) - <double>max(p[0], q[0])
            h = min(p[3], q[3]) - <double>max(p[1], q[1])
            if w <= 0 or h <= 0:
                continue
            inter = w * h
            if inter / (areas[i] + areas[j] - inter) > thr:
                sup[j] = 1
    return nk


def nms(const float[:, ::1] boxes, double thr):
    cdef Py_ssize_t n = boxes.shape[0], nk
    keep_arr = np.empty(n, dtype=np.int64)
    if n == 0:
        return keep_arr
    cdef double[::1] areas = np.empty(n, dtype=np.float64)
    cdef unsigned char[::1] sup = np.zeros(n, dtype=np.uint8)
    cdef long long[::1] keep = keep_arr
    with nogil:
        nk = _nms(&boxes[0, 0], n, thr, &areas[0], &sup[0], &keep[0])
    return keep_arr[:nk]
```

`&boxes[0, 0]`은 N=0이면 범위를 벗어나므로 먼저 빈 배열을 돌려준다. 같은 조건(워밍업 뒤 중앙값)으로 다시 쟀다.

```text
N=1000 C API                     0.440 ms (runs=200)
N=1000 Cython 메모리뷰 인덱싱           0.993 ms (runs=200)
N=1000 Cython 포인터                0.632 ms (runs=200)
N=3000 C API                     4.849 ms (runs=62)
N=3000 Cython 메모리뷰 인덱싱           9.920 ms (runs=31)
N=3000 Cython 포인터                6.199 ms (runs=50)
```

포인터 판은 메모리뷰 인덱싱 판보다 1.6배 빠르고 pybind11 판(5.58 ms)에 가까워진다. `cython -a` 점수가 0이어도 생성된 C 코드가 손으로 짠 C만큼 빠르다는 보장은 없다. 점수는 Python C API 호출 여부만 알려 준다.

### 7.3 호출 오버헤드: 작은 입력에서 경계를 넘는 비용

인자 없는 함수와 N=1 NMS를 `timeit.repeat(number=200_000 또는 20_000, repeat=7)`로 불러 한 번 호출 시간의 최솟값을 적는다.

```python
# bench_misc.py (발췌)
def per_call(stmt_fn, number=200_000, repeat=7):
    ts = timeit.repeat(stmt_fn, number=number, repeat=repeat)
    return min(ts) / number * 1e9  # ns/호출 (repeat 중 최솟값)
```

```text
== 호출 오버헤드 (ns/호출, 200,000회 x 7번 중 최솟값)
noop  Python           32.5
noop  C API            23.7
noop  Cython           40.1
noop  pybind11        114.4
nms(N=1) Python            443.3
nms(N=1) C API             302.4
nms(N=1) Cython           2240.8
nms(N=1) Cython 포인터       1594.0
nms(N=1) pybind11         1071.3
nms(N=1) torchvision     34298.7
```

![호출 오버헤드](/assets/img/posts/python-c-extension-cython-pybind11/call-overhead.webp)
_그림 4. 왼쪽은 인자 없는 함수 호출, 오른쪽은 N=1 NMS 호출 한 번의 시간이다. 오른쪽은 로그 축이다. (출처: 직접 작성)_

`nms(N=1)`이 `noop`보다 더 걸린 시간은 인자 변환·버퍼 획득·결과 생성에 드는 비용이다(측정 1회 안에 `lambda` 호출 비용도 들어 있다).

| 구현 | `noop` (ns) | `nms(N=1)` (ns) | 고정 비용이 큰 곳 |
|---|---:|---:|---|
| Python | 32.5 | 443 | 리스트·튜플 언패킹 |
| C API | **23.7** | **302** | `PyArg_ParseTuple`, `PyObject_GetBuffer`, 리스트 생성 |
| Cython (메모리뷰) | 40.1 | 2241 | 메모리뷰 획득, `np.empty`·`np.zeros` 3회 |
| Cython (포인터) | 40.1 | 1594 | 같은 구조, N=0 분기 외 동일 |
| pybind11 | 114.4 | 1071 | 오버로드 디스패치, `array_t` 변환, 결과 배열 생성 |
| torchvision | - | 34299 | 디스패처, 텐서 생성·정렬 |

- `noop`만 봐도 pybind11은 C API의 약 5배이다. pybind11 함수는 오버로드 목록을 순서대로 시도하는 범용 디스패처를 거친다. C API의 `METH_NOARGS`는 인자 처리 자체가 없다.
- N=1에서는 Cython 판이 Python 판보다 5배 느리다. 결과 배열·넓이·억제 표시용 NumPy 배열을 호출마다 3개 만들고, 메모리뷰 4개를 초기화하기 때문이다. 상자가 몇 개 안 되는 입력으로 수만 번 부르는 구조라면 확장으로 옮겨도 빨라지지 않는다.
- torchvision은 34 µs이다. 7.1절 표에서 N=100일 때 39 µs였던 것과 거의 같다. 작은 N에서는 계산이 아니라 이 고정 비용이 시간을 정한다.

경계를 넘는 비용은 호출 횟수에 비례한다. 작은 입력을 반복해서 넘기는 대신 묶어서 한 번에 넘기는 편이 유리하다. 예를 들어 이미지마다 NMS를 부르는 대신 배치 전체를 넘기고 C 쪽에서 이미지 단위로 돈다.

### 7.4 GIL 해제 효과: 스레드 4개

N=3000 NMS를 스레드 1개로 1번 부른 시간과, 스레드 4개가 동시에 1번씩 부른 시간(wall time)을 비교한다. 각각 3번 재서 최솟값을 적는다. GIL을 놓는 구현이라면 4스레드 시간이 1스레드와 비슷하고, 놓지 않으면 4배 가까이 된다.

```python
# bench_misc.py (발췌)
def run_threads(fn, k):
    ths = [threading.Thread(target=fn) for _ in range(k)]
    t0 = time.perf_counter()
    for t in ths: t.start()
    for t in ths: t.join()
    return time.perf_counter() - t0
```

```text
== 스레드 4개 x N=3000 NMS 1회씩 (wall time, 3번 중 최솟값)
Python                           1스레드   278.39 ms  4스레드  1286.30 ms  비율  4.62
C API (Py_BEGIN_ALLOW_THREADS)   1스레드     4.34 ms  4스레드     5.41 ms  비율  1.25
Cython (with nogil)              1스레드     5.63 ms  4스레드     6.32 ms  비율  1.12
pybind11 (gil_scoped_release)    1스레드     5.03 ms  4스레드     5.84 ms  비율  1.16
pybind11 (GIL 유지)                1스레드     5.07 ms  4스레드    20.42 ms  비율  4.03
```

(Cython 행은 7.2절의 포인터 판 `nms_cy_ptr`로 쟀다.)

GIL을 놓는 세 구현은 일을 4배 하는데 시간이 1.1~1.3배만 늘었다. 같은 pybind11 코드에서 `gil_scoped_release` 한 줄을 빼면 비율이 4.03으로 직렬 실행과 같아진다. 순수 Python은 4.62로 직렬보다도 느리다. GIL을 주고받는 전환 비용이 더해진 것으로 보인다. 확장 모듈을 쓰더라도 GIL을 놓지 않으면 `DataLoader` 워커 스레드나 추론 서버의 스레드 풀에서 병렬성이 생기지 않는다. GIL의 동작은 [GIL과 free-threaded 빌드]({% post_url 2025-03-04-python-gil-free-threading %})에서 자세히 다룬다.

### 7.5 코드량과 빌드 시간

코드 줄 수는 빈 줄과 주석 줄을 뺀 값이다(`analyze.py`). 빌드 시간은 확장을 import 하지 않은 별도 폴더에서 `build/`를 지우고 `build_ext --inplace --force`를 3번 돌린 최솟값이다(`bench_build.py`). Cython 행은 .pyx 세 개(`nms_cy`, `nms_cy_untyped`, `nms_cy_ptr`)의 Cython 번역과 컴파일을 합한 시간이다.

```text
== 코드 줄 수 (빈 줄·주석 줄 제외)
src/nms_py.py          25
src/nms_capi.c         76
src/nms_cy.pyx         31
src/nms_cy_ptr.pyx     38
src/nms_pb.cpp         53
```

```text
C API              빌드   2.4 s (3번 중 최솟값, rc=0)
Cython(.pyx 3개)    빌드   6.7 s (3번 중 최솟값, rc=0)
pybind11           빌드   6.6 s (3번 중 최솟값, rc=0)
```

| 항목 | CPython C API | Cython | pybind11 |
|---|---|---|---|
| 코드 줄 수 | 76 | **31** (포인터 판 38) | 53 |
| 빌드 의존성 | 컴파일러만 | Cython + 컴파일러 | pybind11 헤더 + C++17 컴파일러 |
| 빌드 시간 | **2.4 s** | 6.7 s (.pyx 3개) | 6.6 s |
| N=3000 속도 (Python 대비) | **×57** | ×28 (포인터 판 ×43) | ×48 |
| `noop` 호출 | **23.7 ns** | 40.1 ns | 114.4 ns |
| 참조 카운트·버퍼 해제 | 직접 | 자동 | 자동(RAII) |
| GIL 해제 | 매크로 쌍 | `with nogil:` (컴파일러가 검사) | `gil_scoped_release` (RAII) |
| 잘못된 dtype 입력 | 직접 검사해야 함 | 진입 시 `ValueError` | `forcecast`면 조용히 변환·복사 |

포인터 판의 배수 ×43은 7.1절 Python 시간(266.9 ms)을 7.2절 측정(6.199 ms)으로 나눈 값이다. 두 시간을 잰 실행이 달라 참고치로만 본다. pybind11은 템플릿이 많은 헤더를 컴파일하므로 소스가 53줄이어도 C API의 2.7배가 걸렸다.

## 8. 함정과 체크리스트

### 8.1 pybind11 `forcecast`의 조용한 복사

float64 배열을 세 구현에 넣었다.

```python
# bench_misc.py (발췌)
b64 = make_boxes(1000)[0].astype(np.float64)
for name, f in (("C API", nms_capi.nms), ("Cython", nms_cy.nms), ("pybind11", nms_pb.nms)):
    try:
        r = f(b64, 0.5)
        print(f"float64 입력 {name}: 통과, 결과 {len(r)}개")
    except Exception as e:
        print(f"float64 입력 {name}: {type(e).__name__}: {e}")
```

```text
float64 입력 C API: ValueError: boxes must be a C-contiguous float32 (N, 4) buffer
float64 입력 Cython: ValueError: Buffer dtype mismatch, expected 'const float' but got 'double'
float64 입력 pybind11: 통과, 결과 209개
```

pybind11은 `forcecast` 때문에 float64 배열을 float32 새 배열로 변환해서 받는다. 결과는 맞지만 호출마다 복사가 일어나고, 배열에 값을 써넣는 함수였다면 원본에는 반영되지 않는다. 입력을 수정하는 함수나 큰 배열을 받는 함수에서는 `forcecast`를 빼서 dtype이 다르면 `TypeError`가 나게 하는 편이 안전하다.

### 8.2 체크리스트

- 옮기기 전에 프로파일러로 hot spot이 정말 그 루프인지 확인한다([파이썬 코드 프로파일링]({% post_url 2025-03-27-python-profiling-tools %})). 루프 밖의 변환(`tolist()`, 텐서↔배열)이 더 클 때가 많다.
- NumPy·PyTorch 연산으로 벡터화할 수 있으면 먼저 그렇게 한다. 7.1절에서 NumPy 반벡터화는 N=10000에서 Cython 메모리뷰 판과 비슷했다.
- Cython은 `cython -a`로 루프 안 줄이 0점인지 확인한다. 0점이어도 메모리뷰 2차원 인덱싱은 포인터보다 느릴 수 있다(7.2절).
- 루프 구간에서 GIL을 놓는다. 놓는 구간에서는 Python 객체를 만들거나 참조 카운트를 바꾸지 않는다.
- C API에서는 반환 경로마다 `PyBuffer_Release`와 `free`가 있는지, 각 함수가 참조를 훔치는지(`PyList_SET_ITEM`, `PyTuple_SET_ITEM`) 빌리는지 확인한다.
- 작은 입력을 반복해 넘기는 구조면 호출 오버헤드 때문에 이득이 사라진다. 배치 단위로 한 번에 넘긴다.
- Windows에서 setuptools가 새 Visual Studio를 못 찾으면 개발자 명령 프롬프트 환경에서 `DISTUTILS_USE_SDK=1`을 쓴다. Smart App Control이 켜진 PC에서는 새로 빌드한 .pyd를 처음 불러올 때 `DLL load failed ... 애플리케이션 제어 정책에서 이 파일을 차단했습니다`가 날 수 있다. 이 환경에서는 그대로 다시 실행하면 통과했다.

## 9. 정리

- 같은 NMS 루프를 옮기면 세 방식 모두 Python보다 28~240배 빠르다. 이 예제에서는 C API가 가장 빠르고 pybind11이 그다음이며, Cython은 메모리뷰 인덱싱 대신 포인터를 쓰면 둘에 가까워진다.
- 코드량은 Cython(31줄)이 가장 적고 C API(76줄)가 가장 많다. C API는 참조 카운트와 버퍼 해제를 모든 경로에서 직접 챙겨야 한다.
- 빈 함수(`noop`) 호출 비용은 C API < Cython < pybind11 순이다. N=1 NMS에서는 Cython·pybind11이 순수 Python보다도 느렸다.
- GIL을 놓으면 스레드 4개가 거의 병렬로 돈다. 놓지 않으면 확장 모듈이어도 직렬이다.

Python 코드를 조금씩 고쳐 가며 빠르게 만들고 싶으면 Cython이 맞다. 기존 C++ 코드나 라이브러리를 Python에 노출하려면 pybind11이 맞다. 의존성 없이 호출 비용까지 최소로 하려면 C API를 쓴다. PyTorch 텐서를 직접 받는 연산이라면 `torch.utils.cpp_extension`이 pybind11 위에서 텐서 변환과 빌드를 대신해 준다. 다음 글 [C++/CUDA 커스텀 연산: torch.utils.cpp_extension]({% post_url 2026-03-27-pytorch-cpp-cuda-extension %})에서 이 NMS 같은 연산을 PyTorch 연산자로 등록하는 방법을 다룬다.

## 참고 자료

- Python 문서, [Extending and Embedding the Python Interpreter](https://docs.python.org/3.12/extending/extending.html)
- Python 문서, [Parsing arguments and building values (`PyArg_ParseTuple`)](https://docs.python.org/3.12/c-api/arg.html)
- Python 문서, [Buffer Protocol (`PyObject_GetBuffer`)](https://docs.python.org/3.12/c-api/buffer.html)
- Python 문서, [List Objects (`PyList_SET_ITEM`)](https://docs.python.org/3.12/c-api/list.html)
- Python 문서, [Releasing the GIL from extension code](https://docs.python.org/3.12/c-api/init.html#releasing-the-gil-from-extension-code)
- PEP 3118, [Revising the buffer protocol](https://peps.python.org/pep-3118/)
- Cython 문서, [Typed Memoryviews](https://cython.readthedocs.io/en/latest/src/userguide/memoryviews.html)
- Cython 문서, [Cython for NumPy users (annotate, nogil)](https://cython.readthedocs.io/en/latest/src/userguide/numpy_tutorial.html)
- Cython 문서, [Compiler directives](https://cython.readthedocs.io/en/latest/src/userguide/source_files_and_compilation.html#compiler-directives)
- pybind11 문서, [NumPy (`py::array_t`, `forcecast`)](https://pybind11.readthedocs.io/en/stable/advanced/pycpp/numpy.html)
- pybind11 문서, [Global Interpreter Lock (`gil_scoped_release`)](https://pybind11.readthedocs.io/en/stable/advanced/misc.html#global-interpreter-lock-gil)
- pybind11 문서, [Frequently asked questions](https://pybind11.readthedocs.io/en/stable/faq.html)
- setuptools 문서, [Building Extension Modules](https://setuptools.pypa.io/en/latest/userguide/ext_modules.html)
- torchvision 소스, [`torchvision/csrc/ops/cpu/nms_kernel.cpp`](https://github.com/pytorch/vision/blob/main/torchvision/csrc/ops/cpu/nms_kernel.cpp)
