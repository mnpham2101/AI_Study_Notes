# Python Basics (Quick Reference)

A code-first cheat sheet for developers coming from other languages. Each section shows the syntax and the differences that usually cause bugs.

---

## 1. Logic statements

Python has no braces and no semicolons. A colon `:` opens a block. The **indent** (4 spaces) defines it.

### if / elif / else

```python
if score >= 90:
    grade = "A"
elif score >= 70:
    grade = "B"
else:
    grade = "C"
```

- Use `elif`, not `else if`.
- No brackets around the condition.
- Use `and`, `or`, `not`, not `&&`, `||`, `!`.
- Ternary: `grade = "pass" if score >= 50 else "fail"`
- `in` tests membership: `if "a" in ["a", "b"]:`
- `is` tests identity. Use it for `None`: `if x is None:`
- Chained comparison works: `if 0 < x < 10:`
- Falsy values: `None`, `False`, `0`, `""`, `[]`, `{}`, `()`.
- There is no `switch`. Use `if/elif`, or `match` (Python 3.10+).

| Operator | Meaning |
|---|---|
| `==`, `!=` | equal, not equal |
| `<`, `>`, `<=`, `>=` | compare |
| `and`, `or`, `not` | boolean logic |
| `in`, `not in` | membership |
| `is`, `is not` | identity |

### for loop

`for` iterates over items. It is not a C-style `for(i=0; i<n; i++)`.

```python
for fruit in ["apple", "banana"]:
    print(fruit)

for i in range(3):                 # 0, 1, 2
    print(i)

for i in range(2, 10, 3):          # start, stop (exclusive), step -> 2, 5, 8
    print(i)

for i, fruit in enumerate(fruits): # index + value
    print(i, fruit)

for a, b in zip(list1, list2):     # two lists in parallel
    print(a, b)
```

- `break` exits the loop. `continue` skips to the next round.
- `for ... else`: the `else` block runs only if the loop did **not** hit `break`.

```python
for x in items:
    if x == target:
        break
else:
    print("not found")
```

List comprehension (a `for` loop that builds a list):

```python
squares = [n * n for n in range(5)]            # [0, 1, 4, 9, 16]
evens   = [n for n in range(10) if n % 2 == 0] # with a filter
```

### while loop

```python
count = 0
while count < 3:
    print(count)
    count += 1
```

- There is no `++` or `--`. Use `+= 1` and `-= 1`.
- There is no `do ... while`. Use `while True:` with `break`.

```python
while True:
    line = read()
    if not line:
        break
```

---

## 2. Data structures

| | List | Tuple | Dictionary |
|---|---|---|---|
| Literal | `[1, 2]` | `(1, 2)` | `{"a": 1}` |
| Mutable | yes | no | yes |
| Ordered | yes | yes | yes (insertion order) |
| Access by | index | index | key |
| Similar to | array / ArrayList | fixed record / readonly array | HashMap / object / map |

### List

```python
nums = [10, 20, 30]

nums[0]            # 10
nums[-1]           # 30 (last)
nums[0:2]          # [10, 20] (slice, end exclusive)
nums.append(40)    # add to end
nums.insert(0, 5)  # add at index
nums.pop()         # remove and return last
nums.remove(20)    # remove first matching value
len(nums)          # length
30 in nums         # True
```

- Lists can hold mixed types.
- `b = a` does **not** copy a list. Both names point to the same list. Use `a.copy()` or `a[:]`.

### Tuple

```python
point = (3, 4)
x, y = point       # unpacking
single = (5,)      # one-item tuple needs a comma
point[0] = 9       # TypeError: immutable
```

- Functions that return several values return a tuple: `return a, b`.
- Tuples can be dictionary keys. Lists cannot.

### Dictionary

```python
book = {"title": "Dune", "year": 1965}

book["title"]                # "Dune" (KeyError if missing)
book.get("author")           # None if missing
book.get("author", "n/a")    # default value
book["author"] = "Herbert"   # add or update
del book["year"]             # remove
"title" in book              # True (checks keys)

for key, value in book.items():
    print(key, value)

book.keys()
book.values()
```

- Nested dictionaries are common in API code:

```python
record = {"id": "b1", "values": [0.1, 0.2], "metadata": {"genre": "scifi"}}
record["metadata"]["genre"]  # "scifi"
```

- Merge: `merged = {**d1, **d2}` (later keys win).
- Dictionary comprehension: `{k: v * 2 for k, v in d.items()}`

---

## 3. Functions

### Definition and call

```python
def add(a, b):
    return a + b

result = add(2, 3)     # 5
```

- No return type and no parameter types are required. Optional hints: `def add(a: int, b: int) -> int:`
- No `return` gives back `None`.
- Return several values: `return a, b` (a tuple). Unpack: `x, y = f()`.
- Functions are objects. You can pass them as arguments.

### Positional vs named arguments

```python
add(2, 3)              # positional: order decides
add(a=2, b=3)          # named (keyword): order is free
add(b=3, a=2)          # same result
add(2, b=3)            # mixed: positional first
add(a=2, 3)            # SyntaxError: positional after named
```

Generic form:

```python
myFunction(param1=xyz, param2=abc)
```

- `param1`, `param2` are the parameter names in the function definition.
- `xyz`, `abc` are the values (or variables) you pass.
- Style: no spaces around `=` in a call.
- Python has no function overloading. Use default values and named arguments instead.

### Default values

```python
def greet(name, greeting="Hello"):
    return f"{greeting}, {name}!"

greet("Ann")                   # "Hello, Ann!"
greet("Ann", greeting="Hi")    # "Hi, Ann!"
```

- Parameters with defaults go **after** parameters without defaults.
- **Gotcha:** never use a mutable default such as `def f(x=[])`. The same list is shared across calls. Use `def f(x=None):` and create the list inside.

### `*args` and `**kwargs`

```python
def f(*args, **kwargs):
    print(args)     # tuple of extra positional arguments
    print(kwargs)   # dict of extra named arguments

f(1, 2, a=3)        # args=(1, 2), kwargs={"a": 3}
```

Unpack into a call:

```python
params = {"vector": [0.1, 0.2], "top_k": 3}
index.query(**params)          # same as index.query(vector=[...], top_k=3)

values = [2, 3]
add(*values)                   # same as add(2, 3)
```

### Named arguments in library calls

Most AI and API libraries use named arguments:

```python
index.query(vector=[0.1, 0.2], top_k=3, include_metadata=True)
```

---

## 4. Async, threads, and processes

### Summary

| Tool | Process | Threads | Runs in parallel? | Use for |
|---|---|---|---|---|
| `async` / `await` (`asyncio`) | 1 | 1 | no (concurrent, one thing at a time) | many network / file waits (I/O) |
| `threading`, `ThreadPoolExecutor` | 1 | many | no for Python code (GIL), yes while waiting on I/O | blocking I/O libraries |
| `multiprocessing`, `ProcessPoolExecutor` | many | 1 per process | **yes** | CPU-heavy work |

- `async` / `await` does **not** create a thread or a process.
- It runs on **one thread** in **one process**.
- Tasks take turns. A task gives up control at each `await`.

### async / await

```python
import asyncio

async def fetch(n):
    await asyncio.sleep(1)       # non-blocking wait: other tasks run now
    return n * 10

async def main():
    r = await fetch(1)           # call and wait for one coroutine
    print(r)                     # 10

    results = await asyncio.gather(fetch(1), fetch(2), fetch(3))
    print(results)               # [10, 20, 30] after about 1 second, not 3

asyncio.run(main())              # start the event loop
```

| Keyword | Meaning |
|---|---|
| `async def` | Defines a coroutine function. |
| `await x` | Pause here until `x` is done. Let other tasks run. Only allowed inside `async def`. |
| `asyncio.run(main())` | Create the event loop and run `main()` until it ends. |
| `asyncio.gather(a, b, c)` | Run coroutines together. Returns results in order. |
| `asyncio.create_task(coro)` | Start a coroutine in the background. `await` the task later. |

- `fetch(1)` alone does **not** run the code. It returns a coroutine object. You must `await` it or wrap it in a task.
- A blocking call inside `async def` (`time.sleep`, `requests.get`) freezes **all** tasks. Use async libraries: `asyncio.sleep`, `aiohttp`, `httpx.AsyncClient`.
- Run blocking code without freezing the loop: `await asyncio.to_thread(blocking_func, arg)`. This uses a worker thread.
- Error handling is normal `try / except` around `await`.

### Threads

```python
from concurrent.futures import ThreadPoolExecutor

def download(url):
    ...                                  # blocking I/O call

with ThreadPoolExecutor(max_workers=10) as pool:
    results = list(pool.map(download, urls))
```

- One process, many threads.
- The **GIL** (global interpreter lock) lets only one thread run Python code at a time.
- Threads still help for I/O. The GIL is released while a thread waits on the network or disk.
- Threads do **not** speed up CPU-heavy Python code.
- Newer Python builds (3.13+, free-threaded) can remove the GIL. It is not the default.

### Processes

```python
from concurrent.futures import ProcessPoolExecutor

def heavy(n):
    return sum(i * i for i in range(n))

if __name__ == "__main__":               # required on Windows and macOS
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(heavy, [10**7] * 4))
```

Low-level form:

```python
from multiprocessing import Process

def work(name):
    print("hello", name)

if __name__ == "__main__":
    p = Process(target=work, args=("a",))
    p.start()                            # new OS process
    p.join()                             # wait for it to end
```

- Each process has its own interpreter and its own memory. No GIL sharing.
- Arguments and results are **pickled** (copied) between processes. They must be picklable.
- Starting a process is slower than starting a thread.
- The `if __name__ == "__main__":` guard is required on Windows. Without it, the child process re-runs your script and fails or loops.
- Share data with `multiprocessing.Queue`, `Pipe`, or shared memory.

### Which one?

| Situation | Choose |
|---|---|
| Many HTTP / DB calls, async library available | `asyncio` |
| Many I/O calls, blocking library only | `ThreadPoolExecutor` |
| Heavy computation (math, parsing, image work) | `ProcessPoolExecutor` |
| Async code that must call blocking code | `asyncio.to_thread(...)` |

---

## 5. OOP (classes and objects)

### Class definition

```python
class Person:
    species = "human"                     # class attribute: shared by all instances

    def __init__(self, name, age=0):      # constructor
        self.name = name                  # instance attribute
        self.age = age

    def greet(self):                      # instance method
        return f"Hi, I am {self.name}"

p = Person("Ann", age=30)                 # no `new` keyword
p.greet()                                 # "Hi, I am Ann"
p.name                                    # "Ann"
```

- `class Name:` defines a class. No braces.
- `__init__` is the constructor. It runs when you call `Person(...)`.
- `self` is the current object. It is like `this`, but it must be the **first parameter** of every instance method. You do not pass it when you call.
- Instance attributes are created by assigning to `self.x`. They are not declared in the class body.
- Object creation: `Person(...)`, no `new`.
- Constructor arguments can be named, like any function call.

### Visibility

There are no `public` / `private` keywords. Only naming conventions:

| Name | Meaning |
|---|---|
| `name` | public |
| `_name` | internal use. A convention only. Not enforced. |
| `__name` | name-mangled to `_Person__name`. Hard to reach by accident. Not truly private. |

### Method types

```python
class Counter:
    count = 0

    def inc(self):                  # instance method: gets the object
        Counter.count += 1

    @classmethod
    def reset(cls):                 # class method: gets the class
        cls.count = 0

    @staticmethod
    def is_valid(n):                # static method: gets nothing extra
        return n >= 0
```

- `@classmethod` is often used as an alternative constructor: `Person.from_dict(d)`.
- `@staticmethod` is a plain function placed inside the class namespace.

### Properties (getters and setters)

```python
class Circle:
    def __init__(self, radius):
        self._radius = radius

    @property
    def radius(self):               # read: c.radius
        return self._radius

    @radius.setter
    def radius(self, value):        # write: c.radius = 5
        if value < 0:
            raise ValueError("radius must be >= 0")
        self._radius = value

    @property
    def area(self):                 # computed, read-only
        return 3.14159 * self._radius ** 2
```

- Start with plain public attributes. Add `@property` later if you need validation. Callers do not change.
- Do not write `getX()` / `setX()` methods by habit.

### Inheritance

```python
class Student(Person):                    # Student inherits from Person
    def __init__(self, name, school):
        super().__init__(name)            # call the parent constructor
        self.school = school

    def greet(self):                      # override
        return super().greet() + f" from {self.school}"

s = Student("Bob", "MIT")
isinstance(s, Person)                     # True
issubclass(Student, Person)               # True
```

- Parent classes go in round brackets.
- Call the parent with `super()`.
- Python supports **multiple inheritance**: `class C(A, B):`. The method lookup order is the MRO (`C.__mro__`). Use it sparingly. Mixins are the common safe use.
- Every method is overridable. There is no `virtual`, `override`, or `final` keyword.

### Duck typing and abstract classes

Python does not need a shared interface. If an object has the needed method, it works.

```python
class Dog:
    def speak(self): return "woof"

class Robot:
    def speak(self): return "beep"

for thing in [Dog(), Robot()]:
    print(thing.speak())                  # no common base class needed
```

To force subclasses to implement methods, use `abc`:

```python
from abc import ABC, abstractmethod

class Shape(ABC):
    @abstractmethod
    def area(self): ...

Shape()                                   # TypeError: cannot instantiate abstract class
```

- No `interface` keyword. Use an ABC, or `typing.Protocol` for structural typing.

### Special (dunder) methods

Methods with double underscores customize how objects behave with built-in syntax.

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

- Without `__eq__`, `==` compares identity (same object), not values.

### Dataclasses

For classes that mostly hold data, `@dataclass` generates `__init__`, `__repr__`, and `__eq__`.

```python
from dataclasses import dataclass, field

@dataclass
class Book:
    title: str
    year: int = 0
    tags: list = field(default_factory=list)   # mutable default must use field()

b = Book("Dune", year=1965)
print(b)                                       # Book(title='Dune', year=1965, tags=[])
```

- `@dataclass(frozen=True)` makes instances immutable.
- Fields need type annotations. The types are not enforced at runtime.

### Gotchas

- **Class vs instance attribute:** `self.x = 1` creates an instance attribute. It shadows a class attribute of the same name.
- **Mutable class attributes** (`tags = []` in the class body) are shared by all instances. Create them in `__init__`.
- **Forgetting `self`:** `def greet():` inside a class raises `TypeError` when called on an instance.
- **Forgetting `super().__init__()`** in a subclass leaves parent attributes unset.
- **Everything is an object:** functions, classes, and modules too. A class can be passed around like a value.
