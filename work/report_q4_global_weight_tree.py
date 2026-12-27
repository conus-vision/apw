"""Report actual lossless numeric-tree measurements and package reproducible code."""
import ast
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs'


def load(name):
    return json.loads((OUT / name).read_text(encoding='utf-8'))


def integer(n):
    return f'{n:,}'.replace(',', ' ')


def run():
    names = ['q4_weight_tree_results.json', 'q4_exact_weight_tree_results.json',
             'q4_adaptive_weight_group_results.json', 'q4_tree_formula_results.json']
    tree, exact, adaptive, formula = records = [load(n) for n in names]
    edge = load('q4_weight_tree_edge_tests.json')
    previous = load('q4_matrix_tree_stream_results.json')
    assert all(r['status'] == 'completed' for r in records)
    assert edge['status'] == 'passed' and edge['roundtrips'] == 162
    count = sum(len(r['screening']) for r in records)
    assert count == 102
    assert all(s['bit_exact'] for r in records for s in r['screening'] + r['holdout'])
    full = [s for r in records for s in r.get('full_validation', [])]
    assert all(s['bit_exact'] for s in full)
    unique = {s['name']: s['source_bytes'] for s in full}
    source = tree['test_baseline']['source_bytes']
    baseline = tree['test_baseline']['bytes']
    exact32 = next(r for r in exact['screening'] if r['prefix_bits'] == 32 and r['mode'] == 'conditional')
    old = previous['results']['matrix_tree']
    best_formula = min(formula['screening'], key=lambda r: r['bytes'])
    text = [
        '# Глобальное дерево значений Q4 и формулы его построения', '',
        '27 декабря 2026 года. Локальный эксперимент на Llama 3.1 8B Q4_K_M.', '',
        '**Результат:** дерево числовых значений удалось заменить формулой размером 8–28 байт. '
        'Заметного дополнительного сжатия реальных Q4-весов это не дало. При увеличении числа групп '
        'остатки почти исчезают, но принадлежность весов к группам требует практически столько же данных. '
        'Цель 30% не достигнута; прежний результат 6,740172% для всей Q4-части модели остаётся лучшим подтверждённым результатом предыдущего полного прогона.', '',
        '## Что именно проверено', '',
        'Исходные данные — упакованные блоки Q4_K: 256 весов в 144 байтах, включая 16 байт параметров квантования. '
        'Восстанавливаются исходные 144 байта каждого блока, а не только приблизительные числовые значения. '
        'Модель и её матрицы не изменяются.', '',
        f'Проверено {count} конфигурации: 56 вариантов числового дерева и кодирования остатков, '
        '24 варианта неявного дерева, 10 вариантов с разными правилами внутри подгрупп и 12 вариантов с полиномиальной формулой границ.', '',
        'Обучающая, проверочная и отложенная выборки содержат по 16 371 блоку: '
        '4 190 976 весов и 2 357 424 исходных байта. Каждая охватывает все 193 Q4_K-тензора и все 32 слоя; '
        'внутри каждого тензора три набора блоков не пересекаются. Минимальная квота на тензор дополняется квотой пропорционально его размеру. '
        'Выборка смешивает блоки разных слоёв в одном потоке, поэтому допускает поиск общих значений и закономерностей между слоями.', '',
        'Границы групп и рекурсивные правила пар обучались на обучающей выборке. '
        'Общая таблица вероятностей Q4 из предыдущего прохода использует статистику всей Q4-части, включая проверочные блоки. '
        'Это не полностью независимое обучение вероятностной модели; таблица одинакова у контрольного и нового кодека и её 8192 байта включены в размер. '
        'Для сжатия известного файла это допустимо, но не является тестом обобщения на другую модель.', '',
        f'Дополнительно декодированы {len(unique)} различных полных матриц: '
        f'{integer(sum(unique.values()) // 144 * 256)} весов, {integer(sum(unique.values()))} исходных байт. '
        'Это gate/up слоёв 0, 15, 31 и down слоя 15. Полные матрицы проверяются выбранными вариантами; '
        'все 102 варианта проверены на общей выборке. Новые алгоритмы не прогонялись на всей многогигабайтной модели.', '',
        f'Пройдено {edge["roundtrips"]} дополнительных побитных восстановлений: 9 кодеков остатков, '
        'маленькие блоки, постоянные коды, пустые остатки, глубокие листья, нецелые степени двойки в основании упаковки, '
        'полиномиальные границы. Числовая сетка дополнительно сверялась с FP32-деквантованием GGUF.', '',
        '## Как устроено дерево', '',
        'В общей группе находятся близкие либо побитно одинаковые деквантованные FP32-значения независимо от слоя. '
        'Для каждой исходной позиции её сохранённые параметры Q4 дают только 16 возможных значений. '
        'Кодек сохраняет номер подходящей группы среди этих локально возможных групп; '
        'если в ней несколько исходных Q4-кодов, сохраняет точный остаток. ', '',
        r'$$q_i=q_{\min}(\theta_i,g_i)+r_i.$$' , '',
        'Здесь θ — параметры квантования, g — группа, r — остаток исходного 4-битного кода. '
        'При единственном возможном коде остаток не нужен. Оставшиеся остатки стабильно собираются по '
        'паре «глобальная группа значения, число возможных кодов». Это дополнительный уровень группировки. '
        'Порядок сборки и обратное размещение воспроизводятся из уже декодированных номеров групп и параметров Q4; '
        'отдельная бесплатная карта координат не предполагается.', '',
        'Динамические таблицы вероятностей выводятся из сохранённой общей таблицы и параметров Q4. '
        'В полном контейнере учтены заголовки, таблицы, границы или формулы дерева, правила, параметры квантования, '
        'поток принадлежности, остатки и реальные 64-битные смещения блоков. Повторяющиеся общие таблицы хранятся один раз на матрицу.', '',
        '## Формула вместо хранения дерева', '',
        'Неявное дерево задаётся префиксом упорядоченного двоичного представления FP32:', '',
        r'$$g_b(w)=K(w)\gg(32-b).$$', '',
        'K переводит биты FP32 в монотонный целочисленный ключ: для отрицательных значений инвертирует биты, '
        'для неотрицательных меняет старший бит. Знаки нуля остаются различимыми. '
        'При b=32 каждой группе соответствует ровно одно FP32-представление. Описание правила занимает 8 байт, '
        'независимо от числа встретившихся значений. Проверены b=12, 20, 32.', '',
        'Также проверены линейная и кубическая формулы границ дерева. Коэффициенты берутся из квантилей обучающих значений. '
        'Для G групп и степени p целочисленная граница k вычисляется так:', '',
        r'$$T_k=\left\lfloor\frac{\sum_{j=0}^{p}\binom{p}{j}C_j(G-k)^{p-j}k^j}{G^p}\right\rfloor,\quad k=1,\ldots,G-1.$$' , '',
        'Вычисление идёт в точной целочисленной арифметике, поэтому декодер получает те же границы без ошибок округления. '
        'Линейное описание занимает 20 байт, кубическое — 28 байт, включая тип, число групп и степень. '
        'Проверены G=16, 256, 4096. Не все объявленные группы обязательно содержат веса. '
        'Это компактные формулы границ в пространстве FP32-ключей, не формулы самих весов по их координатам.', '',
        '## Куда переходит объём данных', '',
        f'Ниже один и тот же проверочный набор, исходный размер {integer(source)} байта. '
        'Размеры в таблице — реальные сериализованные байты, включая всё необходимое для декодирования.', '',
        '| Группировка | Принадлежность к группам, байт | Остатки, байт | Полный размер, байт |',
        '|---|---:|---:|---:|',
    ]
    for depth in (1, 4, 12):
        r = next(s for s in tree['screening'] if s['depth'] == depth and s['mode'] == 'conditional')
        text.append(f'| {integer(r["groups"])} числовых групп | {integer(r["membership_bytes"])} | {integer(r["residual_bytes"])} | {integer(r["bytes"])} |')
    text.append(f'| {integer(exact32["groups"])} групп точных FP32-значений, формула b=32 | {integer(exact32["membership_bytes"])} | {integer(exact32["residual_bytes"])} | {integer(exact32["bytes"])} |')
    text += ['',
        f'Контрольный контекстный кодек без нового дерева: **{integer(baseline)} байт**. '
        f'Дерево точных значений: **{integer(exact32["bytes"])} байт**. Разница — один байт, практически нулевая.', '',
        'Полный размер последней строки: 1 986 591 байт принадлежности + 5 байт остатков + '
        '225 375 байт параметров Q4 + 8192 байта вероятностной таблицы + 8 байт формулы + 29 байт заголовка. '
        'Даже при одинаковом числовом значении несколько исходных кодов могут совпадать после деквантования, '
        'например при нулевом масштабе. Поэтому для восстановления именно исходных байтов иногда остаётся остаток.', '',
        'Чем подробнее дерево описывает значение, тем больше информации переносится в номер его группы. '
        'Условное кодирование использует эту информацию почти с той же суммарной стоимостью, что и прямое кодирование Q4. '
        'Это наблюдение для проверенных моделей и преобразований, а не доказательство невозможности лучшего алгоритма.', '',
        '## Разные закономерности внутри групп', '',
        'Проверены условный rANS, упаковка по 4 бита с Zstandard, байтовый поток, первые и вторые разности, '
        'рекурсивные правила пар с Zstandard/Brotli, упаковка в основании фактического числа возможных значений. '
        'Адаптивный вариант выбирает отдельно для каждой подгруппы константу, арифметическую прогрессию по модулю 16, '
        'периодический шаблон, модальное значение с маской исключений, минимальную битность или сжатые остатки. '
        'Тип правила, его параметры, исключения и длины потоков включены в размер.', '',
        '| Вариант | Лучший полный размер на общей выборке, байт |',
        '|---|---:|',
    ]
    for label, r in [('Контрольный контекстный кодек', tree['test_baseline']),
                     ('Числовое дерево с явными границами', min(tree['screening'], key=lambda s: s['bytes'])),
                     ('Неявное дерево по формуле', min(exact['screening'], key=lambda s: s['bytes'])),
                     ('Разные правила в подгруппах', min(adaptive['screening'], key=lambda s: s['bytes'])),
                     ('Полиномиальная формула границ', best_formula)]:
        text.append(f'| {label} | {integer(r["bytes"])} |')
    text += ['',
        'На отложенной выборке лучшая выбранная полиномиальная формула дала '
        f'{integer(formula["holdout"][0]["bytes"])} байт против {integer(tree["holdout_baseline"]["bytes"])} у контроля. '
        'Устойчивого дополнительного выигрыша нет.', '',
        'Полный прогон матриц:', '',
        '| Проверка | Исходных байт | Контроль, байт | Новый вариант, байт |',
        '|---|---:|---:|---:|',
    ]
    for label, r in [('Числовое дерево, 6 gate/up', tree), ('Неявное дерево b=12, 3 gate', exact), ('Адаптивные подгруппы b=20, down слоя 15', adaptive)]:
        rows = r['full_validation']
        text.append(f'| {label} | {integer(sum(s["source_bytes"] for s in rows))} | {integer(sum(s["baseline_bytes"] for s in rows))} | {integer(sum(s["tree_bytes"] for s in rows))} |')
    text += ['',
        'Три gate-матрицы во второй строке входят в шесть матриц первой строки; их нельзя складывать при подсчёте уникального объёма проверки. '
        'Варианты b=12 и b=20 выбраны по результатам выборки; b=32 проверен на общей межслойной выборке, не на всех полных матрицах. '
        'Расхождения в несколько сотен байт на десятках миллионов весов сопоставимы с различиями заголовков, '
        'конечных состояний кодека и округлением целочисленных вероятностей; это не существенный выигрыш от закономерностей.', '',
        'Положительный синтетический контроль: блоки с нулевыми масштабами и периодическими исходными кодами '
        f'сжались с {integer(formula["synthetic_positive_control"]["source_bytes"])} до '
        f'{integer(formula["synthetic_positive_control"]["bytes"])} байт '
        f'({formula["synthetic_positive_control"]["saving_pct"]:.2f}%) с точным восстановлением. '
        'Это показывает, что кодек использует заложенную повторяемость; это не результат на весах реальной модели.', '',
        '## Что означает результат для 30% и VRAM', '',
        f'Прежний полный проход Q4-части: {integer(previous["source_bytes"])} → '
        f'{integer(old["bytes"])} байт, экономия {old["saving_pct"]:.6f}%. '
        'Знаменатель включает все 193 Q4_K-тензора, но исключает Q6_K/F32 и остальную структуру GGUF. '
        'Это нельзя называть уменьшением всего файла Q4_K_M на тот же процент.', '',
        'Новая выборка показывает около 5,82%, а выбранные полные матрицы — около 6,2–6,5%. '
        'Это другой состав данных, одна общая вероятностная таблица и более короткие независимые потоки. '
        'Прямое сравнение этих процентов с прежними 6,74% не измеряет преимущество нового дерева.', '',
        'Формула дерева экономит описание разбиения значений, но не сообщает, какая группа стоит в каждой позиции матрицы. '
        'Для существенного дальнейшего выигрыша нужна закономерность, которая предсказывает веса или их группы по доступным декодеру координатам/контексту, '
        'а точные ошибки предсказания вместе с параметрами обходятся дешевле текущего потока. '
        'Проверенные вложенные группы, повторяющиеся шаблоны и формулы такого выигрыша не выявили. '
        'Это не исключает иной предиктор или иную модель весов.', '',
        'В этом проходе измерялся размер обратимых потоков. GPU-декодер и интеграция с матричным умножением не реализованы; '
        'экономия рабочей VRAM и скорость генерации LLM не измерялись. Python-прототип создаёт крупные временные массивы, '
        'поэтому размер сохранённого потока не равен его пиковому потреблению RAM. '
        'Времена в JSON не следует считать чистым сравнением производительности: часть исследовательских процессов выполнялась одновременно.', '',
        '## Воспроизведение', '',
        'Архив содержит исходники, C-модули и DLL для Windows x64, результаты JSON, агрегированные вероятностные таблицы и параметры дерева. '
        'Исходные веса не включены. Путь к локальному GGUF указан в work/search_channel_groups.py. '
        'Версии зависимостей приведены в outputs/q4_groups_masks_environment.json; команды — в README.txt. '
        'Это исследовательский кодек для доверенных файлов, а не готовый формат с защищённым разбором произвольного входа.', '',
    ]
    report = OUT / 'q4_global_weight_tree_report_ru.md'
    report.write_text('\n'.join(text), encoding='utf-8')
    starts = ['q4_weight_tree_experiment.py', 'q4_exact_weight_tree_experiment.py',
              'q4_adaptive_weight_groups.py', 'q4_tree_formula_experiment.py',
              'test_q4_weight_tree.py', 'report_q4_global_weight_tree.py']
    pending = [ROOT / 'work' / n for n in starts]
    files = set()
    while pending:
        p = pending.pop()
        if p in files:
            continue
        files.add(p)
        for node in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'))):
            modules = ([node.module] if isinstance(node, ast.ImportFrom) and node.module else
                       [a.name for a in node.names] if isinstance(node, ast.Import) else [])
            for module in modules:
                dep = p.parent / (module.split('.')[0] + '.py')
                if dep.is_file():
                    pending.append(dep)
    for stem in ('q4_dynamic_rans', 'q4_rans', 'q4_grammar'):
        for suffix in ('.c', '.dll'):
            files.add(ROOT / 'work' / (stem + suffix))
    results = names + ['q4_weight_tree_edge_tests.json', 'q4_weight_tree_selected.npz',
                       'q4_global_statistics_tables.npz', 'q4_groups_masks_environment.json',
                       'q4_matrix_tree_stream_results.json']
    files.update(OUT / n for n in results)
    files.add(report)
    readme = '''Q4 numeric-value tree and formula experiments. Windows x64, Python 3.13.
Read outputs/q4_global_weight_tree_report_ru.md for scope and conclusions.
Model weights are NOT included. NPZ files contain aggregate statistics/codec models only.
Set MODEL in work/search_channel_groups.py to the original Llama 3.1 8B Q4_K_M GGUF.
Keep the extracted work/ and outputs/ directories side by side.
Dependencies/versions: outputs/q4_groups_masks_environment.json.
Optional rebuild with MinGW GCC, from the extracted root (one command at a time):
gcc -O3 -shared work/q4_rans.c -o work/q4_rans.dll
gcc -O3 -shared work/q4_grammar.c -o work/q4_grammar.dll
gcc -O3 -shared work/q4_dynamic_rans.c -o work/q4_dynamic_rans.dll
Run sequentially from the extracted root; commands write results under outputs/:
python work/test_q4_weight_tree.py
python work/q4_weight_tree_experiment.py
python work/q4_exact_weight_tree_experiment.py
python work/q4_adaptive_weight_groups.py
python work/q4_tree_formula_experiment.py
python work/report_q4_global_weight_tree.py
The shared 8192-byte probability table is included and charged in both codecs.
This is trusted-input research code, with substantial temporary RAM use; no GPU kernel.
'''
    archive = OUT / 'q4_global_weight_tree_experiment.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(ROOT).as_posix())
        z.writestr('README.txt', readme)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert not any(n.endswith(('.gguf', '.npy', '.safetensors')) for n in z.namelist())
    assert 'Глобальное дерево' in report.read_text(encoding='utf-8')
    print(json.dumps({'report': str(report), 'archive': str(archive),
                      'archive_bytes': archive.stat().st_size, 'files': len(files),
                      'configurations': count, 'edge_roundtrips': edge['roundtrips'],
                      'distinct_full_weights': sum(unique.values()) // 144 * 256}, indent=2))


if __name__ == '__main__':
    run()
