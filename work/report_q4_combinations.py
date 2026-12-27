"""Package verified native-Q4 combination results; no model bytes included."""
from pathlib import Path
import json,csv,zipfile,platform,importlib.metadata
ROOT=Path(__file__).resolve().parent;OUT=ROOT.parent/'outputs'
d=json.loads((OUT/'q4_combination_results.json').read_text());assert d['status']=='completed' and d['extended_contexts_completed']
old=json.loads((OUT/'native_q4_patterns_results.json').read_text());S=d['source_total_bytes']
labels=['fast','best_rans','rans_zero_scale','rans_zero_previous','adaptive'];summaries=[]
for label in labels:
    entries=[next(r for r in t['variants'] if r['label']==label) for t in d['full']]
    summaries.append({'label':label,'bytes':sum(r['bytes'] for r in entries),
        'cpu_decode_sum_of_medians_seconds':sum(r['cpu_decode_median_seconds'] for r in entries),
        'saving_percent':100*(1-sum(r['bytes'] for r in entries)/S)})
best=min(summaries,key=lambda r:r['bytes']);fast=next(r for r in summaries if r['label']=='fast')
M=lambda x:f'{x/2**20:.3f}'
rows='\n'.join(f"| {r['label']} | {r['bytes']:,} | {M(r['bytes'])} | {r['saving_percent']:.3f}% | {r['cpu_decode_sum_of_medians_seconds']:.3f} |" for r in summaries)
entropy=[]
for t in d['entropy_diagnostics']:
    entropy.append('| '+t['name']+' | '+' | '.join(f"{t['models'][m]['empirical_cross_entropy_bpw']:.4f}" for m in ['rans_uniform','rans_zero','rans_zero_scale','rans_zero_previous'])+' |')
sources=[
 ('DFloat11, NeurIPS 2025','https://proceedings.neurips.cc/paper_files/paper/2025/hash/8e8b4449c80879215ff2ee47b6dd01a6-Abstract-Conference.html'),
 ('ZipNN, 2025','https://arxiv.org/abs/2411.05239')]
report=f'''# Комбинации сжатия исходного Q4 без потерь

Дата: 27 декабря 2026. Все размеры в МиБ используют 1 048 576 байт.

## Результат относительно исходного Q4

Проверены **34 комбинации** на выборке, затем пять вариантов на трёх полных матрицах FFN блока 15 Llama 3.1 8B. Дополнительно проведены независимые проверки на непересекающихся обучающих и контрольных блоках. Все варианты восстанавливают исходные Q4_K-байты, включая параметры квантования. Деквантование и изменение точности не используются.

Исходный объём трёх матриц: **{S:,} байт / {M(S)} МиБ**.
Предыдущий лучший результат: **{old['best_total_bytes']:,} байт / {M(old['best_total_bytes'])} МиБ**, экономия 4,1%.
Новый лучший результат: **{best['bytes']:,} байт / {M(best['bytes'])} МиБ**, экономия **{best['saving_percent']:.3f}%** относительно Q4.

Цель 30% означала бы {M(S*.7)} МиБ. Она в этих экспериментах **не достигнута**. Новый результат улучшает прежний на {old['best_total_bytes']-best['bytes']:,} байт; проценты 4,1 и {best['saving_percent']:.3f} не складываются.

## Проверенные сочетания

Пять обратимых представлений данных сочетались с шестью компрессорами:

- исходные байты;
- группировка одинаковых позиций байтов внутри Q4_K-блока;
- раздельные поля: два FP16-масштаба, шестибитовые коэффициенты и коды весов;
- вычитание предсказанного центра по модулю 16, преобразование Грея и битовые плоскости;
- стабильная группировка блоков по центру распределения, вычисляемому из их метаданных. Дополнительная карта координат не нужна.

Компрессоры: Zstandard уровней 3 и 15, zlib уровня 9, LZMA уровня 6, bzip2, Brotli уровня 8.

Ещё четыре варианта используют реализованный здесь rANS-кодер на C. Вероятности символов задаются общей таблицей; вероятные значения получают меньшую среднюю длину кода. Проверены таблицы:

1. Одна для всех 4-битовых символов. Имя в коде `rans_uniform` означает единственный контекст, **не равномерные вероятности**: частоты измеряются по данным.
2. 32 контекста по предсказанному положению нуля внутри диапазона кодов.
3. 256 контекстов: положение нуля и корзина масштаба.
4. 512 контекстов: положение нуля и предыдущий символ. Предыдущий символ при декодировании берётся из уже восстановленных данных; исходные коды декодеру не передаются.

Для подгруппы Q4_K известна зависимость `weight = d × scale × q − dmin × min`. Поэтому положение нуля в пространстве кодов можно вычислить из уже хранимых метаданных: `zero = dmin × min / (d × scale)`. Это позволяет выбрать таблицу вероятностей без отдельного индекса контекста на каждый вес. Сами Q4_K-метаданные сжимаются отдельно с помощью Zstandard 15.

## Полные размеры и измеренное время CPU-декодирования

| Вариант | Байт | МиБ | Экономия от Q4 | Сумма медиан CPU-декодирования, с |
|---|---:|---:|---:|---:|
{rows}

`fast` — группировка байтов с Zstandard 3. `best_rans` — 32 контекста по нулю. `rans_zero_scale` — 256 контекстов с масштабом. `rans_zero_previous` — условие на предыдущий символ. `adaptive` — выбор самого маленького из трёх отобранных обычных кодеков и 32-контекстного rANS для каждого чанка; во всех чанках победил rANS. Добавление выбора само по себе не уменьшило размер.

Предварительный отбор использовал 4 096 равномерно выбранных Q4_K-блоков, поэтому большие таблицы выглядели относительно дорогими. После полного прохода отдельно проверены варианты с 256 и 512 контекстами: их служебные данные распределяются на всю матрицу. Более крупная таблица с масштабом дала лучший размер, но увеличила время распаковки.

Время включает восстановление исходной упаковки Q4_K, вычисление контекстов, построение таблиц декодирования и операции NumPy. Для каждой матрицы взята медиана трёх повторных декодирований; в таблице приведена сумма этих медиан. Это локальный CPU-прототип, без закрепления ядер и без изоляции от других программ. Измерения не являются скоростью GPU-инференса.

Быстрый вариант распаковывается примерно в {best['cpu_decode_sum_of_medians_seconds']/fast['cpu_decode_sum_of_medians_seconds']:.1f} раза быстрее лучшего по размеру, но экономит меньше памяти. Это показывает, почему максимальное сжатие и максимальная скорость не обязательно совпадают.

## Насколько далеко до 30%

Q4_K хранит 256 весов в 144 байтах, то есть 4,5 бита на вес с параметрами квантования. Дополнительные 30% требуют в среднем 3,15 бита на вес, включая всё описание формата.

Ниже — измеренная средняя длина кода только для значений q при соответствующих вероятностных моделях, без метаданных и заголовков:

| Матрица | Один контекст | Положение нуля | Ноль + масштаб | Ноль + предыдущий символ |
|---|---:|---:|---:|---:|
{chr(10).join(entropy)}

Проверенные модели оставляют около 3,79–3,86 бита на символ. Даже до добавления масштабов это выше целевых 3,15. Это **не доказательство невозможности** сжать модель на 30%: более сильная модель зависимостей может найти структуру, которую эти варианты не используют. Но простое объединение уже проверенных методов не объясняет, откуда взять недостающую экономию.

Таблицы частот для полного сжатия обучены на соответствующей матрице и целиком оплачены её размером. Отдельный контроль использовал блоки с индексами `0,32,64,...` для обучения и `16,48,80,...` для проверки. Контрольные потоки также реально закодированы и побитово восстановлены; их размеры и стоимость таблиц сохранены в JSON.

## Когда 30% сжатия компенсируют декодирование

Для последовательного чтения и распаковки, при неизменной стоимости матричных вычислений:

`T_old = T_read + T_compute`

`T_new = 0.7 × T_read + T_decode + T_compute`

Выигрыш возникает, когда `T_decode < 0.3 × T_read`. Например, если чтение занимало 10 мс, распаковка должна занять меньше 3 мс. Для полностью ограниченной чтением нагрузки идеальный выигрыш без стоимости декодирования — `1 / 0.7 ≈ 1.43×`.

Это упрощённая последовательная модель: перекрытие чтения, распаковки и вычислений меняет условие. Если сжатие позволяет целиком поместить веса в VRAM и убрать обмен с RAM, ускорение может быть существенно больше за счёт устранения другого узкого места. Поэтому порог 30% не универсален: иногда полезны и несколько процентов, а иногда большой архив почти не помогает скорости.

Практическая комбинация для ускорения должна включать компактные независимые потоки, декодирование на GPU и передачу восстановленной плитки непосредственно в матричное вычисление. Полное промежуточное разворачивание всех весов в VRAM уничтожает экономию памяти. Рабочие буферы, таблицы декодирования и KV-кэш должны входить в итоговый бюджет.

Текущий CPU-декодер предназначен для проверки формата и сравнительных измерений. GPU-ядро, интеграция в LLM и скорость генерации токенов в этом эксперименте не реализованы и не измерены.

## Проверка и воспроизведение

Проверены все исходные байты трёх матриц: суммарно 176 160 768 весов. Каждый полный поток содержит идентификаторы методов, таблицы вероятностей, заголовок и 64-битовые смещения чанков. Всё включено в размер. При невыгодном сжатии чанк сохраняется исходными байтами; стоимость его заголовка остаётся учтённой.

Дополнительные проверки охватывают нулевые данные, случайные коды и редкие крайние символы; 15 обратимых преобразований и 15 полных файлов успешно восстановлены. Исходные веса и их сжатые потоки в архив не включены: они создавались и проверялись в памяти. Код на C, Python, собранная Windows x64 DLL и измерения включены.

Результат относится к одному слою одного Q4_K_M-чекпойнта. Остальные матрицы и Q6_K-тензоры внутри смешанного GGUF не проверялись в этой серии. Нельзя автоматически переносить процент на всю модель.

## Сопоставление с исследованиями

В [DFloat11]({sources[0][1]}) опубликовано примерно 30% точного сжатия BF16-весов с GPU-декодированием. Это подтверждает жизнеспособность сочетания сжатия и быстрого восстановления, но не означает дополнительные 30% поверх уже существующего Q4. [ZipNN]({sources[1][1]}) также рассматривает специальное сжатие весов и раздельное использование структуры числового представления. Эти работы используются как контекст, а не как замена нашим измерениям.
'''
out=OUT/'q4_combinations_report_ru.md';out.write_text(report,encoding='utf-8')
summary={'source_bytes':S,'target_30_percent_bytes':S*.7,'previous_best_bytes':old['best_total_bytes'],
         'new_best_bytes':best['bytes'],'new_saving_percent':best['saving_percent'],'variants':summaries}
(OUT/'q4_combination_summary.json').write_text(json.dumps(summary,indent=2))
with (OUT/'q4_combination_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
versions={'python':platform.python_version()}
for p in ('numpy','gguf','zstandard','brotli'):versions[p]=importlib.metadata.version(p)
(OUT/'q4_combination_environment.json').write_text(json.dumps(versions,indent=2))
readme='''# Native Q4 combination experiments

Windows x64. No model weights are included. Preserve work/ and outputs/.
The tested source checkpoint is selected by MODEL in work/search_channel_groups.py.
Install the Python packages listed in outputs/q4_combination_environment.json.

work/q4_rans.dll is the tested local Windows x64 build. Rebuild if desired:
gcc -O3 -shared -std=c11 -o work/q4_rans.dll work/q4_rans.c

Run in an extracted copy (the output JSONs will be regenerated):
python work/test_q4_combined.py
python work/q4_combination_experiment.py
python work/extend_q4_combinations.py
python work/report_q4_combinations.py

All original packed Q4 bytes are restored and compared. This is a CPU storage
prototype; no GPU inference speed is asserted. Tables and indexes count in sizes.
'''
code=['q4_rans.c','q4_rans.dll','q4_combined_codec.py','q4_combination_experiment.py','extend_q4_combinations.py','test_q4_combined.py','report_q4_combinations.py','search_channel_groups.py','delta_codec.py']
results=['q4_combination_results.json','q4_combination_validation.json','q4_combination_summary.json','q4_combination_summary.csv','q4_combination_environment.json','native_q4_patterns_results.json','q4_combinations_report_ru.md']
archive=OUT/'q4_combinations_experiment.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('README.md',readme)
    for name in code:z.write(ROOT/name,'work/'+name)
    for name in results:z.write(OUT/name,'outputs/'+name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None and z.read('outputs/q4_combinations_report_ru.md')==out.read_bytes()
print(json.dumps({'report':str(out),'archive':str(archive),'summary':summary},indent=2))
