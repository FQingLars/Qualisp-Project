# 📖 Qualisp Book

**Книга по языку программирования Qualisp** — статически типизированному Лиспу для машинного обучения и AI.

Qualisp — диалект Лиспа с полной статической типизацией, JIT-компиляцией прямо по S-выражениям в нативные страницы, без промежуточного IR и без AOT, встроенными тензорами, HLO-графами с автоматическим дифференцированием и нейросимвольной логикой `ns-if`. Один бинарник, без внешних зависимостей для запуска.

Свойства, которые отличают Qualisp от обычного ML-стека:

- **Одно представление программы.** Единственная мастер-копия — S-выражение. JIT-страница и скомпилированный HLO-граф — выбрасываемые кэши, выведенные из формы. AOT-компилятора нет.
- **Полная статика с парными аннотациями и перегрузками.** Общий `:any` запрещён; допустим только ранговый wildcard `(:tensor DTYPE :any)`. Запись — `(x . :fixnum)`, `((expr) . :type)` для результата, `(name (value . :type))` для `defvar`. `defun` с новым набором типов/арности добавляет статическую перегрузку; вызов разрешается проверкой типов на компиляции. Старый позиционный вид удалён. Ошибка типа — отказ компиляции с позицией `file:line:col`.
- **Calling convention вызова.** `entry(frame, env, rt, out)`: кал сам пишет результат в `*out`. Это база полного TCO — хвостовой самовызов становится прыжком, хвостовой вызов другой функции использует повтор кадра; взаимная рекурсия работает на 1M вызовов. С 0.19.17 вызов глобала эмитится инлайном, обязательные `:fixnum`/`:flonum`-параметры живут в raw-слотах, traceback резолвится лениво.
- **Память без GC и без RC.** арена кадров, скоупы, отдельные миры `scratch`/`world` и пул тензорных буферов для eager-скретча и HLO. Для eager-непрерывных `reshape`/`transpose` есть read-only views: запись через view отвергается (`ReadOnlyView`), а `clone`/`defvar`/`to-device` материализуют данные; `t-slice`/`t-rows` по-прежнему копируют. Запись в stable-структуру владеет значением: `set-slot`/`setq` копируют только scratch-часть.
- **Тензоры и графы.** DTypes F16/F32/F64/U8/I64, elementwise `+ - * /`, batched `matmul`, осевые редукции, `softmax`/`log-softmax` по последней оси, `gather`/`scatter-add`, `t-slice`/`t-concat`/`t-copy!`, дифференцируемые `conv2d`/pooling, fused `t-adam-update!`, `defgraph`/`defuse`, forward/backward с O(n)-обратным проходом, `(grad term var)`, autograd `sin/cos/sqrt/atan`, fused-ядра, AVX2-пути и параллельные ядра. `graph-info`/`graph-json`/`graph-dot` показывают параметры, форму, узлы, `peak-bytes` и статус компиляции.
- **Устройства.** CPU — устройство 0; внешний бэкенд регистрируется через `device-register`, тензоры переводятся `to-device`/`to-cpu`, интроспекция — `t-device`/`t-dtype`/`device-pointer`. ROCm-бэкенд поставляется отдельным `.qlsl` (gfx906, f32): elementwise, matmul, transpose, reshape, редукции, softmax и их backward; неподдерживаемые операции дают `DeviceUnsupported`, скомпилированные страницы HLO остаются CPU.
- **ADT и доказательный слой.** `defadt` с конструкторами и полями, `match-adt` с проверкой исчерпываемости и недостижимых ветвей, структурное `equal` для ADT, `write-canonical`/`sha256`, модули `canon` и `fol`.
- **Сокеты и сервисы.** TCP/UDP-примитивы `socket-listen`/`accept`/`connect`/`udp-bind`/`send`/`send-to`/`recv`/`recv-from`/`close` работают со строками и `:u8`-тензорами; UDP `recv-from` возвращает `(data host port)`. Пример `bacteria` показывает NS-RL агента с четырьмя ветками, визуализацией и Q-learning через `t-adam-update!`.
- **Нейросимвольная логика.** `ns-if` с ROBDD-покрытием и дифференцируемыми ветвями, `ns-band`, примитивы `ns-grt`/`ns-geq`/`ns-lss`/`ns-leq`/`ns-and`/`ns-or`/`ns-not`/`ns-eq`/`ns-neq`; мост `neuro` превращает символьный терм в тензорный код.
- **Стандартная библиотека из 18 модулей:** `core`, `error`, `string`, `collections`, `test`, `ml`, `dl`, `symbolic`, `argparse`, `tablet`, `io`, `datetime`, `neuro`, `canon`, `fol`, `json`, `log`, `fs`. Модули можно упаковать в детерминированный `.qlsl` (`qualisp pack`); edge-профиль оставляет в бинаре только bootstrap `core`+`error`. Пакеты ищутся через `--package`/`--path`/`QUALISP_PATH`, а `qualisp.lock` фиксирует SHA-256, имена и версии. Пакеты можно подписывать Ed25519 (`qualisp keygen`/`sign`/`verify`), а политика доверия задаётся ключами и `--require-signature`.
- **Кроссплатформенность.** Linux x86-64 (SysV, AVX2) и Windows x86-64 (`gnu`/`msvc`), W^X через `mmap`/`mprotect` или `VirtualAlloc`/`VirtualProtect`, резерв стека 256 МБ.
- **Инструменты и встраивание.** `qualisp --trace out.json [--backend rocm --backend-package rocm.qlsl] [--package pkg.qlsl] [--path dir] [--lock qualisp.lock] script.qlsp` пишет Chrome Trace JSON; `qprof` агрегирует self/inclusive время. `graph-info`/`graph-json`/`graph-dot` выводят параметры, узлы, `peak-bytes`, статус компиляции и Graphviz. `qualisp pack` собирает `.qlsl`, срез stdlib `slice --with ...` и детерминированный `qualisp.lock` с SHA-256 пакетов. QSRD v1/Q2 с crc32 и секцией `model` (`save-weights`/`load-weights`). `libqualisp.so`/`qualisp.dll` даёт исполняющий C ABI (`ql_session_eval_value` с JSON), Python-пакет `qualisp` — ctypes-обёртку с `Session.eval_value`/`call`; LSP (`qualisp-lsp`, библиотека анализатора) и VSCodium-расширение распространяются отдельно от основного релиза.
- **Проверено.** 1288 тестов на Linux и Windows.

Книга написана для **инженеров с Python-бэкграундом**: каждая глава содержит аналогии с Python, NumPy, PyTorch и scikit-learn.

## Оглавление

| Глава | Тема | Python-аналог |
|-------|------|---------------|
| [01. Введение](book/01-introduction.md) | Что такое Qualisp, философия, пайплайн | «Почему не Python?» |
| [02. Начало работы](book/02-getting-started.md) | Установка, REPL, первый файл, `qprof` | `python`, `pip` |
| [03. Основы языка](book/03-language-basics.md) | S-выражения, типы, `defun`, `let`, макросы, `eval` | синтаксис, `def`, `lambda`, `ast` |
| [04. Система типов](book/04-type-system.md) | Статическая типизация, `:fixnum`, `:tensor`, overload | type hints, mypy |
| [05. Модель памяти](book/05-memory-model.md) | Скоупы, арена кадров, scratch/world | ручное управление памятью |
| [06. Тензоры](book/06-tensors.md) | DType, форма, `tref`/`tset!`, `matmul`, broadcast | NumPy / torch |
| [07. Автоградиент](book/07-autograd.md) | `param`, `grad!`, `grad-of`, `defgraph`, O(n)-backward | `torch.autograd` |
| [08. Глубокое обучение](book/08-deep-learning.md) | Модуль `dl`: слои, обучение, инференс | `torch.nn` |
| [09. Классический ML](book/09-classic-ml.md) | KNN, деревья, ансамбли, метрики, CV | scikit-learn |
| [10. HLO-компиляция](book/10-hlo-compilation.md) | `defgraph`/`defuse`, граф, fused-ядра, пул | `torch.compile`, XLA |
| [11. Устройства](book/11-gpu.md) | CPU, внешний ROCm-бэкенд, `to-device`/`to-cpu`, `.qlsl` | `.to('cuda')` |
| [12. Макросы](book/12-macros.md) | `:syntax`, `&rest`/`&optional`, `macroexpand-all`, `eval` | декораторы, метаклассы |
| [13. Структуры, трейты и ADT](book/13-oop.md) | `defstruct`, `defadt`, `match-adt`, трейты, `impl` | `@dataclass`, `Protocol`, enum |
| [14. Символьное программирование](book/14-symbolic-programming.md) | `ns-if`, ROBDD, `canon`/`fol`, `symbolic`, `neuro` | `match-case`, Prolog |
| [15. Стандартная библиотека](book/15-standard-library.md) | 18 модулей, `json`/`fs`/`log`, `.qlsl`, edge-профиль | `re`, `argparse`, `pathlib` |
| [16. Пакеты и FFI](book/16-packages-and-ffi.md) | `.qlsl`, поиск пакетов, `qualisp.lock`, `libqualisp`, Python, FFI, LSP | `pip`, lock-файл, `ctypes`, `pickle` |
| [17. Разбор примеров](book/17-full-examples.md) | XOR, `term`, аргументы CLI | end-to-end туториалы |
| [18. Шпаргалка](book/18-python-cheatsheet.md) | Qualisp ↔ Python/NumPy/PyTorch/sklearn | справочник |
| [19. Как устроено исполнение](book/19-internals-overview.md) | Путь программы, память, HLO, пакеты, диагностика | CPython internals |
| [20. JIT-компиляция](book/20-jit.md) | Unboxed fixnum, calling convention, TCO, W^X | CPython 3.13 JIT |
| [21. Образы](book/21-images.md) | QSRD v1/Q2, `save-image`, веса модели | `pickle` + `torch.save` |
| [22. Tablet](book/22-tablet.md) | Числовая таблица: `make-tablet`, `where`, `sort-by` | `pandas` |

## Быстрый старт

```bash
# Скачать бинарник (Linux x86_64, релиз v0.20.6)
curl -L https://github.com/FQingLars/Qualisp-Project/releases/download/v0.20.6/qualisp-0.20.6-linux-x86_64 -o qualisp
chmod +x qualisp && mv qualisp ~/.local/bin/

# Windows: qualisp-0.20.6-windows-x86_64.exe со страницы релизов
# Рядом: qprof-0.20.6-{linux-x86_64,windows-x86_64.exe,windows-x86_64.pdb},
# два wheel-пакета, stdlib/ROCm .qlsl и два SHA256SUMS*.txt

# Python-обёртка (опционально)
pip install qualisp-0.20.6-py3-none-linux_x86_64.whl

# Ассеты 0.20.6 — edge-профиль: stdlib.qlsl лежит в wheel.
# Для import ml/dl/string без wheel: qualisp --package stdlib.qlsl script.qlsp
# Поиск пакетов в каталоге: qualisp --path ./packages script.qlsp
# Зафиксировать набор: qualisp pack lock qualisp.lock packages/*.qlsl
# Собрать срез stdlib: qualisp pack slice manifest.qlsp mini.qlsl --with json,fs
# Запуск по lock-файлу: qualisp --lock qualisp.lock script.qlsp
# (qualisp.lock рядом со скриптом подхватывается автоматически)
# Подпись и проверка пакета: qualisp keygen key.pem pub.pem
# qualisp sign pkg.qlsl key.pem && qualisp verify pkg.qlsl --signature pkg.qlsl.sig --trust-key pub.pem
# Внешний бэкенд: qualisp --backend rocm --backend-package rocm.qlsl script.qlsp

# REPL
qualisp
```

```text
Qualisp
> (+ 1 2)
3
> (defun sq ((x . :fixnum)) ((* x x) . :fixnum))
SQ
> (sq 7)
49
```

Запуск файла и профилирование:

```bash
qualisp script.qlsp
qualisp --trace out.json script.qlsp
qprof out.json
```

## Для кого эта книга

- **ML-инженеры на Python**, которым нужен компилируемый язык со статической типизацией, без GIL и с нативной производительностью.
- **Лисперы**, которым нужен современный типизированный инструментарий: тензоры, autograd, HLO, нейросимвольная логика.
- **Исследователи нейросимвольного AI**: `ns-if` с ROBDD-покрытием, дифференцируемые символьные ветви и мост `neuro` из терма в тензорный код.

## Что описывает книга

Книга синхронизирована с **Qualisp 0.20.6** и описывает язык в его текущем состоянии — без истории изменений: устройство и контракты, а не список релизов.

- **Язык и типы** — S-выражения, reader, статическая типизация, `defun`/`lambda`, статические перегрузки, `let*`, `option-do`/`result-do`, `defadt`/`match-adt`, `&optional`/`&rest`, структуры/трейты, `:syntax` и макросы, `eval`, calling convention — гл. 3, 4, 12, 13, 19.
- **Память** — скоупы, арена кадров, миры `scratch`/`world`, пул тензорных буферов для eager и HLO, владение stable-структурами, read-only views, отсутствие GC/RC — гл. 5.
- **ML-подсистемы** — тензоры, batched `matmul`, `softmax`/`log-softmax`, `conv2d`/pooling, `gather`/`scatter-add`, `defgraph`/`defuse`, `grad!`/`grad-of`, `dl`, `ml`, `neuro`, `tablet` — гл. 6–10, 14, 22.
- **Устройства** — CPU-устройство 0, `device-register`, `to-device`/`to-cpu`, интроспекция, внешний ROCm-бэкенд `.qlsl` и ограничения `DeviceUnsupported` — гл. 11.
- **Символьный и доказательный слой** — `symbolic`, `neuro`, `canon`/`write-canonical`/`sha256`, `fol`, JSON-представление — гл. 14, 15.
- **Нейросимвольная логика** — NS-примитивы, `ns-if`, `ns-band`, ROBDD-покрытие, два спуска, диагностика — гл. 14.
- **Инструменты и данные** — 18 модулей stdlib, `.qlsl`/`qualisp pack` (полный пакет, `slice --with`, lock), поиск пакетов `--path`/`QUALISP_PATH`, `qualisp.lock`/`QUALISP_LOCK`, `libqualisp` с JSON `eval_value`, Python `eval_value`/`call`, FFI POSIX/Win64, QSRD v1/Q2, `save-weights`/`load-weights`, `--trace`, `qprof`, `graph-info`/`graph-json`/`graph-dot` — гл. 2, 15, 16, 19, 21.
- **Производительность** — JIT по S-выражениям, инлайн-вызовы и raw-слоты, полный TCO, SIMD AVX2, fused-ядра, read-only views, blocked matmul, Windows-поддержка — гл. 11, 20.

Известные ограничения (подробности — в соответствующих главах):

- **Статическая типизация строгая**: общий `:any` запрещён, аннотации обязательны и записываются парами `(x . :fixnum)`; старый позиционный вид удалён. Единственное исключение — ранговый wildcard `(:tensor DTYPE :any)`. Ламбда-литерал нельзя вызвать напрямую — только через `funcall`.
- **Перегрузки статические, не динамические**: ключ — `(имя, арность, типы параметров)`, тип результата в ключ не входит; имя с несколькими сигнатурами нельзя использовать как значение без явной аннотации.
- **Внешний бэкенд, а не CUDA**: CPU — устройство 0; ROCm-бэкенд поставляется отдельным `.qlsl`, работает на gfx906 (MI50/Radeon VII), ROCm 6.3.3 и только `:f32`. Поддержаны elementwise, matmul (включая batched), transpose, reshape/copy, fill, полные и осевые редукции, `softmax`/`log-softmax` и их backward; `conv2d`/pool/gather/slice/`ns-if` дают `DeviceUnsupported`. Скомпилированные HLO-страницы исполняются на CPU, на устройстве работает интерпретируемый исполнение графа на устройстве.
- **Ограниченный набор платформ**: x86-64 SysV/Win64; других архитектур JIT не поддерживает.
- **Бинарные ассеты**: два `qualisp`, три `qprof`, два Python-wheel, `qualisp-stdlib-0.20.6.qlsl`, `qualisp-rocm-0.20.0.qlsl`, `SHA256SUMS.txt` и `SHA256SUMS-qlsl.txt`; `qualisp-lsp`, `библиотека анализатора` и VSIX распространяются отдельно от основного релиза. `libqualisp`/Python входят в wheel; ROCm-бэкенд — отдельный `.qlsl` (`qualisp pack`). Централизованного реестра пакетов нет — `.qlsl` распространяется файлом, поиск задаётся `--path`/`QUALISP_PATH`, а `qualisp.lock` фиксирует набор пакетов. FFI под Windows требует Win64-трамплина.
- **Read-only views, а не writable**: eager-непрерывные `reshape`/`transpose` возвращают view, но запись через него отвергается (`ReadOnlyView`); `t-slice`/`t-rows` копируют, `t-slice` принимает только статические смещения и длины. `t-copy!` — единственная явная запись на месте.
- **Ограничения тензорного API**: `tensor-shape`, `t+`, `t*`, `tensor-dtype`, `sigmoid` отсутствуют — elementwise делает обычный `+`/`*`; `softmax`/`log-softmax` работают по последней оси тензора любого ранга, `argmax` без оси — только 1-D, `argmax t axis` — только последняя ось. `:i64` — точные целочисленные данные, не дифференцируется.
- **Ограничения stdlib и dl**: 18 модулей, `async` отдельным модулем не существует (есть примитивы `future`/`await`), `FFI` и `NS` не являются импортируемыми модулями. `dl` работает только с `:f32`; слои функциональные, чекпоинт параметров собирает вызывающий код. `json`/`fs`/`log`/`canon`/`fol` — обычные модули stdlib, а не часть `tablet`.
- **ADT**: `defadt` и `match-adt` проверяют исчерпываемость и недостижимые ветви; `equal` для ADT структурное, для мутабельных `defstruct` — по идентичности. Флаг `:sealed` сохраняется, но межмодульное закрытие пока не форсируется.
- **Образы и сериализация**: QSRD v1/Q2 и `save-image`/`save-weights` есть, но `qsrd-save`/`qsrd-load` как API отсутствуют.
- **Тестирование**: 1288 тестов, без системы сюит `deftest`/`run-tests`.

## Лицензия

Условия использования компилятора определяются его репозиторием; эта книга — документация проекта.
