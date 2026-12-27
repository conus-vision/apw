"""Build a self-contained report and a source-only reproducibility bundle."""
from pathlib import Path
import ast,json,zipfile,importlib.metadata,platform

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'outputs'
def load(name):return json.loads((OUT/name).read_text())
def integer(n):return f'{n:,}'.replace(',',' ')
def percent(n):return f'{n:.4f}%'
def row(name,r):return f'| {name} | {integer(r["bytes"])} | {percent(r["saving_pct"])} |'

def run():
    whole=load('whole_model_value_counts.json')
    masks=load('q4_peeling_masks_results.json');numeric=masks['numeric_masks']
    hybrid=load('q4_hierarchy_hybrid_results.json');baseline=hybrid['same_granularity_global_baseline']
    hierarchy=load('q4_hierarchy_results.json');profiles=load('q4_profile_groups_results.json')
    advanced=load('q4_profile_advanced_results.json');inventory=load('q4_repeat_inventory.json')
    tests=load('q4_groups_masks_edge_tests.json')
    for r in (whole,masks,hybrid,hierarchy,profiles,advanced,inventory):assert r['status']=='completed'
    assert tests['status']=='passed' and 'groups_with_repetitions' in whole
    text=[
      '# Повторяющиеся веса, иерархические правила и последовательные маски Q4',
      '', 'Дата: 27 декабря 2026 года. Результаты локального CPU-эксперимента.', '',
      '**Результат:** проверены 55 конфигураций правил/профилей, гибрид с выбором метода и 16 вариантов последовательных масок. При одинаковом размере кодируемого потока лучший результат остался у прежнего условного rANS: 6,7747% дополнительного сжатия Q4_K на полной тестовой матрице. Цель 30% не достигнута. Это результат проверенных методов на этих данных, а не доказательство предела сжимаемости.', '',
      '**Что измерялось.** Локальный Llama 3.1 8B Q4_K_M из Ollama; идентификатор файла: sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29. Веса не изменялись. Число различных значений подсчитано по всему чекпойнту, а новые кодеки сравнивались на blk.15.ffn_down.weight: 58 720 256 весов, 229 376 блоков Q4_K, 33 030 144 исходных байта (31,5 MiB). Инвентаризация повторяющихся блоков дополнительно выполнена для gate/up этого же слоя.', '',
      'Каждый исходный блок Q4_K содержит 256 кодов по 4 бита и 16 байт параметров: всего 144 байта, или 4,5 бита на вес. В строках результатов ниже учтены параметры квантования, словари, таблицы вероятностей, индексы, остатки, исключения и заголовки. Проверка — равенство каждого восстановленного байта исходному Q4, включая метаданные.', '',
      '## Сколько групп одинаковых значений', '',
      f'Во всех {integer(whole["parameters"])} параметрах найдено **{integer(whole["unique_fp32_values"])} различных FP32-представлений** после эталонного деквантования GGUF. Из них {integer(whole["groups_with_repetitions"])} встречаются минимум дважды, а {integer(whole["singleton_groups"])} — один раз. Два потоковых битовых множества позволяют посчитать это без хранения всей деквантованной модели; объём множеств — 1 GiB.', '',
      'Это смешанный Q4_K_M-чекпойнт: Q4_K — '+integer(whole['parameters_by_type']['Q4_K'])+' параметров, Q6_K — '+integer(whole['parameters_by_type']['Q6_K'])+', F32 — '+integer(whole['parameters_by_type']['F32'])+'. Это не подсчёт исходных весов модели до квантования. Равенство определяется побитно для FP32; +0 и -0 различаются, если встречаются.', '',
      '| Матрица слоя 15 | Число весов | Различных деквантованных значений |',
      '|---|---:|---:|',
    ]
    for entry in inventory['tensors']:
        v=entry['exact_fp32_values'];text.append(f'| {entry["name"]} | {integer(v["count"])} | {integer(v["unique_values"])} |')
    text += ['',f'В down-матрице {integer(numeric["groups_with_repetitions"])} значений повторяются, {integer(numeric["singleton_groups"])} встречаются один раз. Самое частое значение — 0, оно встречается {integer(numeric["top_groups"][0]["count"])} раз. Первые 32 наиболее частые группы вместе покрывают только {integer(numeric["variants"][-1]["removed_values"])} позиций из 58 720 256.', '',
      'У Q4 есть всего 16 локальных кодов, но это не 16 чисел на всю модель: масштаб и смещение меняются между группами. Глобальный словарь всех найденных FP32-значений требует 22 бита на обычный индекс фиксированной длины, плюс сам словарь; это значительно дороже локального Q4. Этот расчёт относится к прямому словарю с фиксированными индексами, а не к любому возможному кодеку.', '',
      '## Как проверена предложенная схема масок', '',
      'Группы извлекаются в порядке убывания частоты. В первой маске 0 означает членство в выбранной группе, 1 — позицию, остающуюся для дальнейшего кодирования. Вторая маска относится только к оставшимся позициям, а не снова ко всей матрице. Последняя из 16 групп кодов восстанавливается без своей маски. Неизвлечённые коды сжимаются условным rANS.', '',
      'Пример: для [A, B, A, C, B, A] первая маска A равна 010110, остаток [B, C, B]. Маска B для остатка равна 010, последний C подразумевается. Координаты отдельных элементов не хранятся, но информацию об их расположении несут маски.', '',
      'Проверены сырые битовые маски, маски со Zstandard и условные бинарные маски rANS. Последний вариант использует известные параметры квантования исходных позиций. Общая таблица вероятностей и порядок групп входят в поток.', '',
      '| Маски для локальных Q4-кодов | Полный размер, байт | Экономия к исходному Q4_K |',
      '|---|---:|---:|',row('Прямой rANS, без масок — контроль',baseline)]
    labels={'raw_bitmaps':'Сырые маски','zstd_bitmaps':'Zstandard-маски','conditional_rans_masks':'Условные rANS-маски'}
    for r in masks['code_masks']:text.append(row(f'{labels[r["kind"]]}, групп {r["groups_removed"]}',r))
    text += ['',
      'Отрицательная экономия означает увеличение размера. Все 12 вариантов прошли побитную проверку. Лучший вариант с условными масками занимает 30 792 530 байт — на 67 байт больше прямого rANS. Разница практически нулевая. При одной и той же вероятностной модели цепочка условных бинарных решений передаёт примерно ту же информацию, что прямое кодирование символа; небольшие различия создают округление вероятностей и оформление потоков.', '',
      'Отдельно проверено удаление одинаковых **числовых значений**, а не одинаковых 4-битных кодов. Маски сжимаются Zstandard, таблица удалённых FP32-значений хранится явно. По значению и сохранённым параметрам локального Q4 восстанавливается исходный код; если он неоднозначен, формат записывает точное исключение. На реальной полной матрице исключений не понадобилось, а отдельный тест нулевых масштабов проверил этот путь.', '',
      '| Удалено наиболее частых числовых групп | Полный размер, байт | Экономия |',
      '|---|---:|---:|']
    for r in numeric['variants']:text.append(row(str(r['groups_removed']),r))
    text += ['',
      f'Если применить несжатые последовательные маски ко всем {integer(numeric["distinct_values"])} числовым группам, сумма их длин составит {integer(numeric["all_numeric_groups_raw_shrinking_mask_bits"])} бит — около 1,18 TB только масок. Это точный подсчёт длин для данной схемы и порядка групп; такой файл не создавался. Сжатые маски могут быть намного меньше. Число не является нижней границей любого сжатия.', '',
      '## Более сложные правила и их комбинации', '',
      'Проверены: 24 варианта рекурсивной замены частых пар правилами; 15 словарей векторов с одним или двумя уровнями точных остатков; 12 вариантов групповых вероятностных профилей; 4 варианта профилей, обученных на всей матрице. В первых трёх семействах обучающая, тестовая и контрольная выборки не пересекаются. Выбранные варианты затем проверены на полной матрице. Для профилей, обученных на всей матрице, все обученные таблицы входят в размер файла.', '',
      '| Метод, полная down-матрица | Размер, байт | Экономия |',
      '|---|---:|---:|',row('Рекурсивные правила + Brotli',hierarchy['full'][0]),row('Векторные шаблоны + точные остатки',hierarchy['full'][1]),row('3 бита профиля на 128 весов + точные коды',profiles['full']),row('3 бита профиля на 1024 веса + точные коды',min(advanced['full'],key=lambda r:r['bytes'])),row('Прямой rANS, поток целой матрицы',baseline), '',
      'Словарь заменяет повторяющийся шаблон коротким номером, но остаток всё равно нужен: похожие блоки не равны. Второй уровень словаря уменьшал остатки, однако добавлял индексы и таблицы; в проверенных конфигурациях суммарный размер становился хуже.', '',
      'В трёх полных матрицах все 229 376 исходных блоков Q4_K в каждой матрице оказались различными. Для шаблонов из четырёх 4-битных кодов встретились почти все 65 536 комбинаций: номер шаблона требует 16 бит, то есть столько же, сколько исходные четыре кода, а словарь добавляется сверху. Из 7 340 032 шаблонов длиной восемь кодов в down-матрице 7 309 595 различны. Шаблоны длиной 16 и 32 кода внутри каждой из трёх матриц не повторились. Речь о проверенных выровненных шаблонах, не обо всех возможных сдвигах или преобразованиях.', '',
      'Гибрид предлагал на каждом фрагменте прежний rANS, рекурсивные правила, векторный словарь, профили и исходные байты. После учёта общих таблиц и выбора минимального размера все 56 фрагментов выбрали прежний rANS: 30 874 095 байт, экономия 6,5275%.', '',
      '**Справедливое сравнение:** 6,5275% относится к отдельным потокам по 4096 блоков Q4. Значение 6,7747% получено прежним кодеком, когда вся матрица кодируется одним потоком. Поэтому рост с 6,53% до 6,77% нельзя приписывать новым закономерностям. Более крупный поток меняет компромисс между размером, независимым доступом и параллельным декодированием.', '',
      '## Проверки и пределы выводов', '',
      f'Каждый сериализованный вариант декодирован с проверкой равенства всех исходных Q4-байтов. Дополнительно пройдены {tests["codec_cases"]} проверки масок и рекурсивных правил на реальных данных, постоянных кодах, всех 16 символах и нулевых масштабах; проверены пустые остатки, нечётные хвосты упаковки и счётчик повторов через границу порций.', '',
      'Это CPU-прототипы формата хранения. Проценты показывают размер сжатого потока, а не уже достигнутую экономию рабочей VRAM или ускорение LLM. Для работы непосредственно из такого представления потребуется интеграция декодера с вычислениями; временные буферы и состояние декодирования тоже занимают память. Новая скорость инференса и GPU-декодирования здесь не измерялась.', '',
      'Количество одинаковых значений измерено на всей модели. Проценты новых способов сжатия относятся к указанной матрице, а не ко всему чекпойнту. Никакой потери точности поверх уже выполненного Q4-квантования кодеки не добавляют. Возврат точности исходной неквантованной модели не заявляется.', '',
      '## Воспроизведение', '',
      'В ZIP находятся исходники Python/C, соответствующие DLL Windows, исходные JSON-результаты, тесты и этот отчёт. Весов модели в архиве нет. Путь к локальному GGUF задаётся через MODEL в work/search_channel_groups.py. Создайте outputs, если запускаете файлы отдельно. Требуются Python, NumPy, SciPy, scikit-learn, gguf, zstandard и brotli; зафиксированные версии находятся в environment.json.', '',
      'C-модули собираются GCC как разделяемые библиотеки: `gcc -O3 -shared work/q4_rans.c -o work/q4_rans.dll` (аналогично q4_grammar и q4_profile_fit); для q4_value_set добавьте `-mpopcnt`. Затем запускайте скрипты из корня набора: `python work/test_q4_groups_masks.py`, `python work/count_model_values.py`, `python work/q4_repeat_inventory.py`, `python work/q4_hierarchy_experiment.py`, `python work/q4_profile_groups.py`, `python work/q4_profile_advanced.py`, `python work/q4_hierarchy_hybrid.py`, `python work/q4_peeling_masks.py`. Полные прогоны потребуют нескольких минут и нескольких GiB RAM. Код предназначен для собственных доверенных потоков эксперимента; это не готовый декодер произвольных входных файлов.', '',
    ]
    report=OUT/'q4_groups_and_masks_report_ru.md';report.write_text('\n'.join(text),encoding='utf-8')
    environment={'python':platform.python_version(),'platform':platform.platform(),'packages':{n:importlib.metadata.version(n) for n in ('numpy','scipy','scikit-learn','gguf','zstandard','brotli')}}
    (OUT/'q4_groups_masks_environment.json').write_text(json.dumps(environment,indent=2))
    starts=['count_model_values.py','q4_peeling_masks.py','test_q4_groups_masks.py','q4_hierarchy_experiment.py','q4_profile_groups.py','q4_profile_advanced.py','q4_hierarchy_hybrid.py','q4_repeat_inventory.py','report_q4_groups_masks.py']
    files=set();pending=[ROOT/'work'/p for p in starts]
    while pending:
        p=pending.pop()
        if p in files:continue
        files.add(p)
        for node in ast.walk(ast.parse(p.read_text(encoding='utf-8'))):
            modules=([node.module] if isinstance(node,ast.ImportFrom) and node.module else [a.name for a in node.names] if isinstance(node,ast.Import) else [])
            for module in modules:
                dep=p.parent/(module.split('.')[0]+'.py')
                if dep.is_file():pending.append(dep)
    for stem in ('q4_value_set','q4_rans','q4_grammar','q4_profile_fit'):
        for suffix in ('.c','.dll'):files.add(ROOT/'work'/(stem+suffix))
    results=['whole_model_value_counts.json','q4_peeling_masks_results.json','q4_hierarchy_hybrid_results.json','q4_hierarchy_results.json','q4_profile_groups_results.json','q4_profile_advanced_results.json','q4_repeat_inventory.json','q4_groups_masks_edge_tests.json','q4_groups_masks_environment.json']
    files.update(OUT/n for n in results);files.add(report)
    archive=OUT/'q4_groups_and_masks_experiment.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):z.write(p,p.relative_to(ROOT).as_posix())
        z.writestr('README.txt','See outputs/q4_groups_and_masks_report_ru.md. No model weights are included. Environment: outputs/q4_groups_masks_environment.json.\n')
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(json.dumps({'report':str(report),'zip':str(archive),'files':len(files),'zip_bytes':archive.stat().st_size,'report_bytes':report.stat().st_size},indent=2))

if __name__=='__main__':run()
