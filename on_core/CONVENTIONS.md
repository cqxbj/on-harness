# On Harness Code Convention

适用于整个 `on_core` 包。 / Applies to the entire `on_core` package.

## 中文

### 约定一：行为归属

核心判断：**对象是主动的还是被动的。**

- 有自己主动的行为：生命周期、状态管理、执行动作、协调协作者 → `class`，行为写成 methods。
- 被动数据：只被读取、修改或计算 → `dataclass`；外部操作写成 module functions，对象自己的局部行为（派生 property、校验、私有字段访问）仍可写成 methods。

1. 这是对象自己要做的主动行为吗？ → method
2. 这是可复用策略/算法/格式化吗？ → module function
3. 这是对被动数据的操作吗？ → module function

补充：

- `class` 的私有状态只由自己的 methods 使用。
- `dataclass` 不是“禁止 method”，而是“不把外部策略塞进 dataclass”。
- `dataclass` 可以有私有字段、派生只读 property 和 `__post_init__` 校验，但不承担主动状态管理。
- 公共 API 保持 method 形态。
- module function 只能使用对象的公开数据；需要私有字段时，行为应属于该对象。

例外：enum、exception、Protocol/ABC、框架基类、资源对象，按语言/框架惯例处理。

例子：

- `Context` 是被动数据 → `dataclass` + `needs_compaction(context)`。
- `CoreConfig` 是被动数据 → `dataclass`，没有行为。
- `CompactionResult.changed` 是局部派生行为；`format_compaction_result(result)` 是外部格式化。
- `SessionRuntime` 有主动行为 → `class` + `runtime.start()`。
- `ToolManager` 有主动行为 → `class` + `manager.execute()`。

### 约定二：类型与依赖边界

- **避免使用 `Any` 作为类型标注。** 优先使用具体类型、`Protocol`、泛型或联合类型；不要为了省事把接口写成 `Any`。确实需要处理未知数据时，在边界处收窄类型并说明原因。
- **`on_core` 必须保持独立。** 可以依赖标准库和第三方库，但不能 import 或调用 `on_core` 包外的模块（例如 `on_desktop`）。`on_core` 内部模块之间可以互相 import；这条规则只约束包对外的依赖。依赖只能从 `on_desktop` 指向 `on_core`，不能反向。应用层数据由 host 通过参数、配置对象或 `Protocol` 传入。

## English

### Convention 1: Behavior ownership

Key test: **is the object active or passive?**

- Has its own active behavior: lifecycle, state management, performing actions, coordinating collaborators → `class`, with behavior in methods.
- Passive data: only read, modified, or computed over → `dataclass`; external operations go in module functions, while local behavior (derived properties, validation, private-field access) may still be methods.

1. Is this the object's own active behavior? → method
2. Is this a reusable strategy, algorithm, or formatter? → module function
3. Is this an operation on passive data? → module function

Notes:

- A `class`'s private state is used only by its own methods.
- A `dataclass` is not forbidden from having methods; it just should not absorb external strategy.
- A `dataclass` may have private fields, derived read-only properties, and `__post_init__` validation, but does not own active state management.
- Keep public API as methods.
- A module function may only use an object's public data; if it needs private fields, the behavior belongs on that object.

Exception: enums, exceptions, Protocol/ABCs, framework base classes, and resource objects follow language/framework conventions.

Examples:

- `Context` is passive data → `dataclass` + `needs_compaction(context)`.
- `CoreConfig` is passive data → `dataclass`, with no behavior.
- `CompactionResult.changed` is local derived behavior; `format_compaction_result(result)` is external formatting.
- `SessionRuntime` has active behavior → `class` + `runtime.start()`.
- `ToolManager` has active behavior → `class` + `manager.execute()`.

### Convention 2: Types and dependency boundaries

- **Avoid `Any` as a type annotation.** Prefer concrete types, `Protocol`, generics, or unions; do not use `Any` to bypass type design. When handling unknown data, narrow the type at the boundary and document why.
- **`on_core` must remain independent.** It may depend on the standard library and third-party libraries, but must not import or call modules outside the `on_core` package (for example, `on_desktop`). Modules inside `on_core` may import each other; this rule only constrains dependencies leaving the package. Dependencies may point from `on_desktop` to `on_core`, never the reverse. Application data is passed in by the host through parameters, config objects, or `Protocol`.
