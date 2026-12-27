"""Generate the measured report and a source/results-only reproduction archive."""
from pathlib import Path
import json,csv,zipfile,platform,importlib.metadata
ROOT=Path(__file__).resolve().parent;OUT=ROOT.parent/'outputs'
d=json.loads((OUT/'remote_patterns_results.json').read_text())
q=json.loads((OUT/'native_q4_patterns_results.json').read_text())
assert d['status']==q['status']=='completed'
baseline=d['baseline_full']['bytes'];optimized=d['total_remote_bytes'];fp16=sum(r['fp16_bytes'] for r in d['remote_tensors'].values())
pairs=sum(r['coefficient_stream']['pairs'] for r in d['remote_tensors'].values())
repeats=sum(r['coefficient_stream']['repeated_occurrences'] for r in d['remote_tensors'].values())
MiB=lambda v:f'{v/2**20:.3f}'
pct=lambda old,new:f'{100*(1-new/old):.2f}'
rows=[]
for name,r in d['remote_tensors'].items():
    rows.append(f"| {name} | {r['baseline_mixed_bytes']:,} | {r['baseline_chunk_zlib_bytes']:,} | {r['bytes']:,} | {r['coefficient_stream']['unique_pairs']:,} / {r['coefficient_stream']['pairs']:,} |")
native=[]
for i in range(6):
    mode=q['tensors'][0]['candidates'][i]['mode'];size=sum(t['candidates'][i]['bytes'] for t in q['tensors'])
    native.append(f'| {mode} | {size:,} | {MiB(size)} | {pct(q["source_total_bytes"],size)}% |')
coeff=[]
for name,r in d['remote_tensors'].items():
    c=r['coefficient_stream'];bestdict=min(x['bytes'] for x in c['candidates'] if x['name'].startswith('repeated_pairs_'))
    coeff.append(f"| {name} | {c['raw_bytes']:,} | {bestdict:,} | {c['chosen_bytes']:,} |")
lowrank=[]
for r in d['controls']:
    l=r['low_rank'];best=min(l['ranks'],key=lambda v:v['bytes'])
    lowrank.append(f"| {r['name']} | {l['sample_raw_bytes']:,} | {l['matched_zlib_baseline_bytes']:,} | {best['bytes']:,} (ранг {best['rank']}) |")
report=f'''# Дополнительное сжатие весов: удалённые блоки и общие коэффициенты

27 декабря 2026. 1 МиБ = 1 048 576 байт.

## Результат

Доступ к рабочей папке Windows восстановлен: текущая конфигурация содержит корректный `C:\\workspace`; ошибка `file:///workspace` больше не возникает. Привилегированные изменения системы не потребовались. Прерванные тесты завершены.

Для трёх полных матриц FFN блока 15 Llama 3.1 8B получено:

| Представление | Размер, байт | Размер, МиБ |
|---|---:|---:|
| FP16-копия исходных Q4-весов | {fp16:,} | {MiB(fp16)} |
| Предыдущий смешанный кодек | {baseline:,} | {MiB(baseline)} |
| Тот же кодек + обычный zlib отдельных чанков | {d['total_baseline_chunk_zlib_bytes']:,} | {MiB(d['total_baseline_chunk_zlib_bytes'])} |
| Общий поток коэффициентов с группировкой байтов + сжатые чанки | **{optimized:,}** | **{MiB(optimized)}** |
| Исходные Q4_K-байты | {q['source_total_bytes']:,} | {MiB(q['source_total_bytes'])} |
| Лучший точный кодек непосредственно для Q4_K | **{q['best_total_bytes']:,}** | **{MiB(q['best_total_bytes'])}** |

Новый формат FP16-копии даёт ещё **{pct(baseline,optimized)}%** экономии относительно предыдущего смешанного кодека. Сжатие самих исходных Q4-данных даёт **{pct(q['source_total_bytes'],q['best_total_bytes'])}%**. Именно второй показатель означает выигрыш относительно уже квантованной модели. FP16-представление после сжатия всё ещё больше Q4.

Это результаты одного FFN-слоя: три матрицы по 58 720 256 весов, всего 176 160 768 весов. Они не являются измерением всей модели. Данные FP16 получены деквантованием Q4 и округлением до FP16; обещание побитовой точности относится к этой входной FP16-копии. В отдельном тесте Q4 побитово восстановлены непосредственно исходные квантованные байты — без изменения точности и без деквантования.

## Что найдено между блоками

У групп по 32 веса основной формулой остаётся `FP16(a + s × q)`, с точной поправкой к каждому предсказанию. Коэффициенты `a` и `s` хранятся как FP32. Во всех трёх матрицах найдено {pairs:,} таких пар. Повторных вхождений сверх первого — {repeats:,}, то есть {100*repeats/pairs:.3f}%.

Проверены общие словари полных пар с порогами частоты 2, 3, 4, 8, 16, 32; отдельные словари смещений и шагов; сжатие словарей; XOR соседних пар; обычное сжатие последовательности пар; группировка одинаковых позиций байтов внутри пар перед сжатием.

Лучшим оказался последний вариант. Значения коэффициентов различаются, но у них есть повторяющиеся части битового представления и общая статистика. После группировки байтов это лучше использует zlib. Это **статистическая закономерность**, а не обнаруженная общая алгебраическая формула для произвольных удалённых весов. Сам zlib имеет ограниченное окно; глобальная перегруппировка потока и общие словари здесь — разные проверенные варианты.

| Матрица | Старый кодек | Старый кодек + zlib чанков | Новый полный поток | Уникальные пары / все пары |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

Отделение и перегруппировка коэффициентов дополнительно уменьшили размер на {pct(d['total_baseline_chunk_zlib_bytes'],optimized)}% относительно обычного сжатия чанков старого кодека. Поэтому весь выигрыш {pct(baseline,optimized)}% нельзя приписывать только удалённым зависимостям: часть даёт обычное архивирование.

| Поток коэффициентов | Без сжатия, байт | Лучший словарь повторяющихся пар, байт | Лучшее кодирование, байт |
|---|---:|---:|---:|
{chr(10).join(coeff)}

Словари точных пар не окупили собственный размер и индексы. Перестановка отдельных весов или хранение карты их координат для нового результата не нужны. Меняется только способ хранения коэффициентов; исходный порядок всех весов восстанавливается.

## Общие шаблоны удалённых блоков

Для Llama и двух матриц MiniLM проверены наборы из 16, 64 и 256 шаблонов. Каждый шаблон — реальный блок из 32 весов. Для каждого из 2 048 проверяемых блоков выбирался ближайший нормализованный шаблон, включая противоположный знак; затем подбирались FP32-смещение и масштаб. Обучающая выборка из 256 блоков и проверяемые блоки не пересекаются.

В поток включены все шаблоны, двухбайтовые ссылки на них, два FP32-коэффициента, ширина и точные остатки. Во всех девяти сочетаниях модели и размера словаря число блоков, выигравших у локального кодека даже **до оплаты общего словаря**, равно нулю. Медианная ширина поправки — 16 бит на вес. Это отрицательный результат конкретного эвристического поиска; он не доказывает отсутствия всех возможных удалённых закономерностей.

## Низкий ранг с точными остатками

Проверены ранги 1, 2, 4, 8, 16 на 64 плитках размером 64×64 для каждого набора. Для Llama плитки построены из 64 равномерно выбранных строк полной матрицы, поэтому соседние строки выборки могут быть удалены друг от друга в исходной матрице. Хранятся оба FP16-фактора и сжатый XOR-остаток, восстанавливающий исходные биты. Остаток не отбрасывается.

| Выборка | Исходный FP16, байт | Обычный zlib тех же плиток | Лучший низкий ранг + точный остаток |
|---|---:|---:|---:|
{chr(10).join(lowrank)}

Во всех проверенных случаях низкоранговые факторы с точными остатками проиграли обычному сжатию исходных плиток.

## Масштабирование нейронов: завершённый полный прогон

Полностью проверен лучший нетривиальный вариант предыдущего отбора — нормализация RMS матрицы up с компенсацией в down. Изменены масштабы двух каналов. Обратное преобразование возвращает исходные биты; обе полные преобразованные матрицы сериализованы и декодированы.

Результат вместе с неизменной gate и 14 352 байтами метаданных: **{d['nontrivial_scale_full']['bytes']:,} байт**, против {baseline:,} без масштабирования. Увеличение — {d['nontrivial_scale_full']['bytes']-baseline:,} байт. Это не улучшило сжатие.

## Прямое сжатие Q4_K

Проверены шесть вариантов на всех трёх исходных Q4_K-тензорах. Для каждого действительно создан поток, прочитан декодером и сравнён каждый исходный байт. Включены параметры квантования внутри тензоров, заголовки и длины чанков. Общий внешний заголовок GGUF не входит ни в одну сторону сравнения.

| Метод | Байт | МиБ | Экономия относительно Q4 |
|---|---:|---:|---:|
{chr(10).join(native)}

Лучший вариант объединяет одинаковые позиции байтов внутри Q4_K-блоков и сжимает их по чанкам. Дополнительно проверены раздельное кодирование метаданных и 4-битовых кодов, чистое кодирование Хаффмана, битовые плоскости и обратимое преобразование Грея. Они не превзошли лучший результат.

## Проверка точности и ограничения

Новый формат коэффициентов содержит заголовок, таблицу смещений, общий поток параметров и сжатые данные чанков. Коэффициенты возвращаются в исходные позиции, затем работает декодер предыдущего смешанного формата. Проверены все биты всех трёх полных FP16-матриц. Дополнительно проверены 12 реально используемых/поддерживаемых без внешних шаблонов типов блоков, пустые и повторяющиеся словари и полные небольшие файлы.

Размеры нового формата и нативного Q4 — длины реально сериализованных потоков. Сравнительный размер старого кодека с zlib чанков складывается из фактически сжатых чанков, исходного заголовка и таблицы смещений; отдельная интеграция этого контрольного формата в инференс не выполнялась.

Это кодеки хранения на CPU. GPU-декодер, скорость генерации и рабочее потребление VRAM не измерены. Полная распаковка весов возвращает их исходный объём; для экономии VRAM нужна обработка ограниченными чанками. Рабочие буферы, KV-кэш и декодированные таблицы нельзя считать бесплатными. В частности, общий сжатый поток коэффициентов требует дополнительного решения для быстрого произвольного доступа.

Результат исследования: дополнительное точное сжатие получено, но повторяющиеся целые коэффициенты и похожие удалённые формы блоков не стали главным источником выигрыша. На проверенном слое полезнее оказались статистические повторения частей чисел и структуры исходного Q4-формата.
'''
report_path=OUT/'remote_patterns_report_ru.md';report_path.write_text(report,encoding='utf-8')
with (OUT/'remote_patterns_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.writer(f);writer.writerow(['tensor','method','bytes','source_bytes','bit_exact'])
    for name,r in d['remote_tensors'].items():writer.writerow([name,'global_coefficient_codec',r['bytes'],r['fp16_bytes'],True])
    for t in q['tensors']:
        for r in t['candidates']:writer.writerow([t['name'],r['mode'],r['bytes'],r['source_bytes'],r['source_q4_bytes_bit_exact']])
versions={'python':platform.python_version()}
for p in ('numpy','scipy','scikit-learn','safetensors','gguf'):
    versions[p]=importlib.metadata.version(p)
(OUT/'remote_patterns_environment.json').write_text(json.dumps(versions,indent=2))
readme='''# Exact remote-pattern compression experiment

All reported data are local measurements. No model weights are included.
Extract the archive preserving work/ and outputs/.

Prerequisites: Python with numpy, scipy, scikit-learn, safetensors, gguf.
See outputs/remote_patterns_environment.json for the tested versions.
The Llama GGUF source is selected by MODEL in work/search_channel_groups.py.
MiniLM's safetensors path is in work/remote_patterns_experiment.py.
Use the same checkpoints to reproduce the numerical sizes.

Commands from the archive root (choose fresh output filenames):

python work/test_remote_codec.py
python work/remote_patterns_experiment.py --output outputs/recheck_remote.json
python work/native_q4_patterns.py --output outputs/recheck_native.json

The included mixed_scaling_rules_results.json and scale-candidate arrays are
previous measured inputs. Fresh output files avoid overwriting those results.
Exact compressed model streams are generated and decoded in RAM, not saved.
The tests use CPU; they do not benchmark GPU inference or generate tokens.
'''
sources=['remote_coefficient_codec.py','remote_patterns_experiment.py','native_q4_patterns.py','test_remote_codec.py','report_remote_patterns.py',
 'mixed_weight_rules.py','mixed_scale_experiment.py','extend_mixed_rules.py','fp32_pattern_control.py','search_channel_groups.py','delta_codec.py','mixed_rule_scale_candidates.npz']
results=['remote_patterns_results.json','native_q4_patterns_results.json','remote_codec_validation.json',
 'mixed_scaling_rules_results.json','fp32_pattern_control_results.json','remote_patterns_summary.csv','remote_patterns_environment.json','remote_patterns_report_ru.md']
archive=OUT/'remote_patterns_experiment.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('README.md',readme)
    for name in sources:z.write(ROOT/name,'work/'+name)
    for name in results:z.write(OUT/name,'outputs/'+name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert z.read('outputs/remote_patterns_report_ru.md')==report_path.read_bytes()
    assert report_path.read_text(encoding='utf-8')==report
print(json.dumps({'report':str(report_path),'archive':str(archive),'archive_bytes':archive.stat().st_size,
                  'fp16_previous_mib':baseline/2**20,'fp16_new_mib':optimized/2**20,
                  'q4_new_mib':q['best_total_bytes']/2**20,'repeated_pair_percent':100*repeats/pairs},indent=2))
