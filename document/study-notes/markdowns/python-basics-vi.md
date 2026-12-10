# Python Basics (Quick Reference) — Hướng dẫn cơ bản

Bảng tham khảo nhanh cho các lập trình viên từ các ngôn ngữ khác. Mỗi phần trình bày cú pháp và các điểm khác biệt thường gây lỗi.

---

## 1. Logic statements — Các câu lệnh logic

Python không có dấu ngoặc nhọn và dấu chấm phẩy. Dấu hai chấm `:` mở một khối code. **indent** (4 khoảng trắng) định nghĩa nó.

### if / elif / else

```python
if score >= 90:
    grade = "A"
elif score >= 70:
    grade = "B"
else:
    grade = "C"
```

- Dùng `elif`, không phải `else if`.
- Không có dấu ngoặc quanh điều kiện.
- Dùng `and`, `or`, `not`, không phải `&&`, `||`, `!`.
- Ternary: `grade = "pass" if score >= 50 else "fail"`
- `in` kiểm tra membership: `if "a" in ["a", "b"]:`
- `is` kiểm tra identity. Dùng nó cho `None`: `if x is None:`
- Chained comparison hoạt động: `if 0 < x < 10:`
- Giá trị falsy: `None`, `False`, `0`, `""`, `[]`, `{}`, `()`.
- Không có `switch`. Dùng `if/elif` hoặc `match` (Python 3.10+).

| Operator | Ý nghĩa |
|---|---|
| `==`, `!=` | bằng, không bằng |
| `<`, `>`, `<=`, `>=` | so sánh |
| `and`, `or`, `not` | logic boolean |
| `in`, `not in` | membership |
| `is`, `is not` | identity |

### for loop — Vòng lặp for

`for` lặp qua các phần tử. Nó không phải là C-style `for(i=0; i<n; i++)`.

```python
for fruit in ["apple", "banana"]:
    print(fruit)

for i in range(3):                 # 0, 1, 2
    print(i)

for i in range(2, 10, 3):          # start, stop (exclusive), step -> 2, 5, 8
    print(i)

for i, fruit in enumerate(fruits): # index + value
    print(i, fruit)

for a, b in zip(list1, list2):     # hai danh sách song song
    print(a, b)
```

- `break` thoát khỏi vòng lặp. `continue` bỏ qua vòng hiện tại.
- `for ... else`: khối `else` chỉ chạy nếu vòng lặp **không** hit `break`.

```python
for x in items:
    if x == target:
        break
else:
    print("not found")
```

List comprehension (một vòng lặp `for` xây dựng một danh sách):

```python
squares = [n * n for n in range(5)]            # [0, 1, 4, 9, 16]
evens   = [n for n in range(10) if n % 2 == 0] # với bộ lọc
```

### while loop — Vòng lặp while

```python
count = 0
while count < 3:
    print(count)
    count += 1
```

- Không có `++` hoặc `--`. Dùng `+= 1` và `-= 1`.
- Không có `do ... while`. Dùng `while True:` với `break`.

```python
while True:
    line = read()
    if not line:
        break
```

---

## 2. Data structures — Cấu trúc dữ liệu

| | List | Tuple | Dictionary |
|---|---|---|---|
| Literal | `[1, 2]` | `(1, 2)` | `{"a": 1}` |
| Mutable | có | không | có |
| Ordered | có | có | có (insertion order) |
| Access by | index | index | key |
| Similar to | array / ArrayList | fixed record / readonly array | HashMap / object / map |

### List

```python
nums = [10, 20, 30]

nums[0]            # 10
nums[-1]           # 30 (cái cuối)
nums[0:2]          # [10, 20] (slice, end exclusive)
nums.append(40)    # thêm vào cuối
nums.insert(0, 5)  # thêm tại index
nums.pop()         # xóa và trả về cuối
nums.remove(20)    # xóa giá trị đầu tiên khớp
len(nums)          # độ dài
30 in nums         # True
```

- Danh sách có thể chứa các kiểu hỗn hợp.
- `b = a` **không** copy danh sách. Cả hai tên trỏ đến cùng một danh sách. Dùng `a.copy()` hoặc `a[:]`.

### Tuple

```python
point = (3, 4)
x, y = point       # unpacking
single = (5,)      # tuple một phần tử cần dấu phẩy
point[0] = 9       # TypeError: immutable
```

- Hàm trả về nhiều giá trị trả về tuple: `return a, b`.
- Tuple có thể là dictionary keys. Danh sách thì không.

### Dictionary

```python
book = {"title": "Dune", "year": 1965}

book["title"]                # "Dune" (KeyError nếu thiếu)
book.get("author")           # None nếu thiếu
book.get("author", "n/a")    # giá trị mặc định
book["author"] = "Herbert"   # thêm hoặc cập nhật
del book["year"]             # xóa
"title" in book              # True (kiểm tra keys)

for key, value in book.items():
    print(key, value)

book.keys()
book.values()
```

- Dictionary lồng nhau phổ biến trong mã API:

```python
record = {"id": "b1", "values": [0.1, 0.2], "metadata": {"genre": "scifi"}}
record["metadata"]["genre"]  # "scifi"
```

- Merge: `merged = {**d1, **d2}` (các key sau thắng).
- Dictionary comprehension: `{k: v * 2 for k, v in d.items()}`

---

## 3. Functions — Hàm số

### Definition and call — Định nghĩa và gọi

```python
def add(a, b):
    return a + b

result = add(2, 3)     # 5
```

- Không cần kiểu trả về và không cần kiểu tham số. Optional hints: `def add(a: int, b: int) -> int:`
- Không `return` trả về `None`.
- Trả về nhiều giá trị: `return a, b` (một tuple). Unpack: `x, y = f()`.
- Hàm là objects. Bạn có thể truyền chúng như các đối số.

### Positional vs named arguments — Tham số vị trí vs tên

```python
add(2, 3)              # positional: thứ tự quyết định
add(a=2, b=3)          # named (keyword): thứ tự tự do
add(b=3, a=2)          # cùng kết quả
add(2, b=3)            # mixed: positional trước
add(a=2, 3)            # SyntaxError: positional sau named
```

Dạng chung:

```python
myFunction(param1=xyz, param2=abc)
```

- `param1`, `param2` là tên tham số trong định nghĩa hàm.
- `xyz`, `abc` là giá trị (hoặc biến) bạn truyền.
- Style: không có khoảng trắng quanh `=` trong một lệnh gọi.
- Python không có function overloading. Dùng giá trị mặc định và named arguments thay vào đó.

### Default values — Giá trị mặc định

```python
def greet(name, greeting="Hello"):
    return f"{greeting}, {name}!"

greet("Ann")                   # "Hello, Ann!"
greet("Ann", greeting="Hi")    # "Hi, Ann!"
```

- Tham số với mặc định đi **sau** tham số không có mặc định.
- **Gotcha:** không bao giờ dùng mutable default như `def f(x=[])`. Danh sách tương tự được chia sẻ qua các lệnh gọi. Dùng `def f(x=None):` và tạo danh sách bên trong.

### `*args` and `**kwargs`

```python
def f(*args, **kwargs):
    print(args)     # tuple của đối số vị trí thêm
    print(kwargs)   # dict của named arguments thêm

f(1, 2, a=3)        # args=(1, 2), kwargs={"a": 3}
```

Unpack thành một lệnh gọi:

```python
params = {"vector": [0.1, 0.2], "top_k": 3}
index.query(**params)          # giống như index.query(vector=[...], top_k=3)

values = [2, 3]
add(*values)                   # giống như add(2, 3)
```

### Named arguments in library calls — Tham số được đặt tên trong lệnh gọi thư viện

Hầu hết các thư viện AI và API dùng named arguments:

```python
index.query(vector=[0.1, 0.2], top_k=3, include_metadata=True)
```

---

## 4. Async, threads, and processes — Async, threads, và processes

### Summary — Tóm tắt

| Tool | Process | Threads | Chạy song song? | Dùng cho |
|---|---|---|---|---|
| `async` / `await` (`asyncio`) | 1 | 1 | không (concurrent, một lúc một) | nhiều network / file waits (I/O) |
| `threading`, `ThreadPoolExecutor` | 1 | nhiều | không cho mã Python (GIL), có khi chờ I/O | blocking I/O libraries |
| `multiprocessing`, `ProcessPoolExecutor` | nhiều | 1 mỗi process | **có** | CPU-heavy work |

- `async` / `await` **không** tạo thread hoặc process.
- Nó chạy trên **một thread** trong **một process**.
- Tasks thay phiên nhau. Task từ bỏ điều khiển tại mỗi `await`.

### async / await

```python
import asyncio

async def fetch(n):
    await asyncio.sleep(1)       # non-blocking wait: tasks khác chạy giờ
    return n * 10

async def main():
    r = await fetch(1)           # gọi và chờ một coroutine
    print(r)                     # 10

    results = await asyncio.gather(fetch(1), fetch(2), fetch(3))
    print(results)               # [10, 20, 30] sau khoảng 1 giây, không 3

asyncio.run(main())              # bắt đầu event loop
```

| Keyword | Ý nghĩa |
|---|---|
| `async def` | Định nghĩa một coroutine function. |
| `await x` | Tạm dừng ở đây cho đến khi `x` xong. Để tasks khác chạy. Chỉ được phép bên trong `async def`. |
| `asyncio.run(main())` | Tạo event loop và chạy `main()` cho đến khi kết thúc. |
| `asyncio.gather(a, b, c)` | Chạy coroutines cùng nhau. Trả về kết quả theo thứ tự. |
| `asyncio.create_task(coro)` | Bắt đầu coroutine ở background. `await` task sau. |

- `fetch(1)` riêng **không** chạy mã. Nó trả về coroutine object. Bạn phải `await` nó hoặc wrap nó trong task.
- Một lệnh gọi blocking bên trong `async def` (`time.sleep`, `requests.get`) đông lạnh **tất cả** tasks. Dùng async libraries: `asyncio.sleep`, `aiohttp`, `httpx.AsyncClient`.
- Chạy mã blocking mà không đông lạnh vòng lặp: `await asyncio.to_thread(blocking_func, arg)`. Cái này dùng worker thread.
- Error handling là `try / except` bình thường quanh `await`.

### Threads

```python
from concurrent.futures import ThreadPoolExecutor

def download(url):
    ...                                  # blocking I/O call

with ThreadPoolExecutor(max_workers=10) as pool:
    results = list(pool.map(download, urls))
```

- Một process, nhiều threads.
- **GIL** (global interpreter lock) chỉ cho một thread chạy mã Python cùng lúc.
- Threads vẫn giúp cho I/O. GIL được phát hành khi thread chờ trên network hoặc disk.
- Threads **không** tăng tốc độ mã Python heavy-CPU.
- Bản dựng Python mới (3.13+, free-threaded) có thể xóa GIL. Nó không phải mặc định.

### Processes

```python
from concurrent.futures import ProcessPoolExecutor

def heavy(n):
    return sum(i * i for i in range(n))

if __name__ == "__main__":               # yêu cầu trên Windows và macOS
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(heavy, [10**7] * 4))
```

Dạng low-level:

```python
from multiprocessing import Process

def work(name):
    print("hello", name)

if __name__ == "__main__":
    p = Process(target=work, args=("a",))
    p.start()                            # OS process mới
    p.join()                             # chờ nó kết thúc
```

- Mỗi process có interpreter riêng và memory riêng. Không chia sẻ GIL.
- Arguments và results được **pickled** (copy) giữa processes. Chúng phải là picklable.
- Khởi động process chậm hơn khởi động thread.
- Guard `if __name__ == "__main__":` yêu cầu trên Windows. Mà không, child process re-runs script và thất bại hoặc loop.
- Chia sẻ dữ liệu với `multiprocessing.Queue`, `Pipe`, hoặc shared memory.

### Which one? — Cái nào?

| Tình huống | Chọn |
|---|---|
| Nhiều HTTP / DB calls, async library có sẵn | `asyncio` |
| Nhiều I/O calls, blocking library chỉ | `ThreadPoolExecutor` |
| Heavy computation (math, parsing, image work) | `ProcessPoolExecutor` |
| Async code phải gọi blocking code | `asyncio.to_thread(...)` |

---

## 5. OOP (classes and objects) — OOP (classes và objects)

### Class definition — Định nghĩa class

```python
class Person:
    species = "human"                     # class attribute: chia sẻ bởi tất cả instances

    def __init__(self, name, age=0):      # constructor
        self.name = name                  # instance attribute
        self.age = age

    def greet(self):                      # instance method
        return f"Hi, I am {self.name}"

p = Person("Ann", age=30)                 # không có từ khóa `new`
p.greet()                                 # "Hi, I am Ann"
p.name                                    # "Ann"
```

- `class Name:` định nghĩa class. Không có dấu ngoặc nhọn.
- `__init__` là constructor. Nó chạy khi bạn gọi `Person(...)`.
- `self` là object hiện tại. Nó giống như `this`, nhưng nó phải là **tham số đầu tiên** của mỗi instance method. Bạn không truyền nó khi gọi.
- Instance attributes được tạo bằng cách gán cho `self.x`. Chúng không được khai báo trong class body.
- Tạo object: `Person(...)`, không có `new`.
- Constructor arguments có thể được đặt tên, giống bất kỳ lệnh gọi hàm nào.

### Visibility — Hiển thị

Không có từ khóa `public` / `private`. Chỉ quy ước đặt tên:

| Tên | Ý nghĩa |
|---|---|
| `name` | public |
| `_name` | internal use. Chỉ quy ước. Không được thi hành. |
| `__name` | name-mangled thành `_Person__name`. Khó đạt tới vô tình. Không thực sự private. |

### Method types — Loại method

```python
class Counter:
    count = 0

    def inc(self):                  # instance method: lấy object
        Counter.count += 1

    @classmethod
    def reset(cls):                 # class method: lấy class
        cls.count = 0

    @staticmethod
    def is_valid(n):                # static method: không lấy gì thêm
        return n >= 0
```

- `@classmethod` thường dùng như constructor thay thế: `Person.from_dict(d)`.
- `@staticmethod` là hàm thuần túy đặt bên trong class namespace.

### Properties (getters and setters) — Properties (getters và setters)

```python
class Circle:
    def __init__(self, radius):
        self._radius = radius

    @property
    def radius(self):               # đọc: c.radius
        return self._radius

    @radius.setter
    def radius(self, value):        # viết: c.radius = 5
        if value < 0:
            raise ValueError("radius must be >= 0")
        self._radius = value

    @property
    def area(self):                 # computed, read-only
        return 3.14159 * self._radius ** 2
```

- Bắt đầu với plain public attributes. Thêm `@property` sau nếu bạn cần validation. Callers không thay đổi.
- Không viết `getX()` / `setX()` methods như thói quen.

### Inheritance — Kế thừa

```python
class Student(Person):                    # Student kế thừa từ Person
    def __init__(self, name, school):
        super().__init__(name)            # gọi parent constructor
        self.school = school

    def greet(self):                      # override
        return super().greet() + f" from {self.school}"

s = Student("Bob", "MIT")
isinstance(s, Person)                     # True
issubclass(Student, Person)               # True
```

- Parent classes đi trong dấu ngoặc tròn.
- Gọi parent với `super()`.
- Python hỗ trợ **multiple inheritance**: `class C(A, B):`. Thứ tự tìm kiếm method là MRO (`C.__mro__`). Dùng nó một cách tiết kiệm. Mixins là use case an toàn phổ biến.
- Mỗi method đều có thể ghi đè. Không có từ khóa `virtual`, `override`, hoặc `final`.

### Duck typing and abstract classes — Duck typing và abstract classes

Python không cần interface chung. Nếu object có method cần, nó hoạt động.

```python
class Dog:
    def speak(self): return "woof"

class Robot:
    def speak(self): return "beep"

for thing in [Dog(), Robot()]:
    print(thing.speak())                  # không cần base class chung
```

Để ép subclasses triển khai methods, dùng `abc`:

```python
from abc import ABC, abstractmethod

class Shape(ABC):
    @abstractmethod
    def area(self): ...

Shape()                                   # TypeError: cannot instantiate abstract class
```

- Không có từ khóa `interface`. Dùng ABC hoặc `typing.Protocol` cho structural typing.

### Special (dunder) methods — Special (dunder) methods

Methods với double underscores tùy chỉnh cách objects hoạt động với built-in syntax.

| Method | Triggered by |
|---|---|
| `__init__(self, ...)` | `Person(...)` |
| `__str__(self)` | `str(p)`, `print(p)` (human-readable) |
| `__repr__(self)` | `repr(p)`, debugging output |
| `__eq__(self, other)` | `p1 == p2` |
| `__lt__(self, other)` | `p1 < p2` |
| `__len__(self)` | `len(p)` |
| `__getitem__(self, key)` | `p[key]` |
| `__iter__(self)` | `for x in p` |
| `__enter__` / `__exit__` | `with p:` |
| `__call__(self, ...)` | `p(...)` |

```python
class Point:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __repr__(self):
        return f"Point({self.x}, {self.y})"

    def __eq__(self, other):
        return self.x == other.x and self.y == other.y
```

- Mà không có `__eq__`, `==` so sánh identity (cùng object), không phải values.

### Dataclasses

Cho classes chủ yếu giữ dữ liệu, `@dataclass` tạo `__init__`, `__repr__`, và `__eq__`.

```python
from dataclasses import dataclass, field

@dataclass
class Book:
    title: str
    year: int = 0
    tags: list = field(default_factory=list)   # mutable default phải dùng field()

b = Book("Dune", year=1965)
print(b)                                       # Book(title='Dune', year=1965, tags=[])
```

- `@dataclass(frozen=True)` làm instances immutable.
- Fields cần type annotations. Các loại không được thi hành ở runtime.

### Gotchas — Các lỗi

- **Class vs instance attribute:** `self.x = 1` tạo instance attribute. Nó che giấu class attribute với cùng tên.
- **Mutable class attributes** (`tags = []` trong class body) được chia sẻ bởi tất cả instances. Tạo chúng trong `__init__`.
- **Quên `self`:** `def greet():` bên trong class tăng `TypeError` khi gọi trên instance.
- **Quên `super().__init__()`** trong subclass để lại parent attributes chưa được set.
- **Mọi thứ đều là object:** functions, classes, và modules quá. Class có thể được truyền xung quanh như giá trị.
