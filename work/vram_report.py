"""Assemble the measured VRAM report and a reproducible source/result bundle."""
import ast,csv,hashlib,io,json,statistics,zipfile
from pathlib import Path
from speculative_full_model import ROOT,OUT

TAGS=[
 ('original_none0','Исходная Q4_K_M, наш движок'),
 ('mixed_native_none0','Смешанная точность, без ANS'),
 ('mixed_ans_none0','ANS, страницы 16 КиБ'),
 ('mixed_ans_4k_none0','ANS, страницы 4 КиБ'),
 ('mixed_ans_native256','ANS 16 КиБ + native-кэш 256 МиБ¹'),
 ('mixed_ans_fp16256','ANS 16 КиБ + FP16-кэш 256 МиБ¹'),
 ('original_none0_graph','Исходная Q4_K_M + CUDA Graphs'),
 ('mixed_native_none0_graph','Смешанная точность + CUDA Graphs'),
 ('mixed_ans_none0_graph','ANS 16 КиБ + CUDA Graphs'),
 ('mixed_ans_4k_none0_graph','ANS 4 КиБ + CUDA Graphs'),
 ('mixed_ans_native256_graph','ANS 16 КиБ + native-кэш 256 МиБ + Graphs²')]

def read(name):return json.loads((OUT/name).read_text(encoding='utf8'))

def run():
 runs={tag:read('vram_runs/'+tag+'.json') for tag,_ in TAGS}
 assert all(r['status']=='completed' and len(r['runs'])==4 for r in runs.values())
 baseline=runs['original_none0'];native=runs['mixed_native_none0'];ans=runs['mixed_ans_none0'];fast=runs['mixed_ans_4k_none0']
 quality=read('vram_profile_quality.json');native_runtime=read('vram_native_baseline.json')
 v4=read('vram_validation_mixed_ans_4k.json');assert v4['status']=='passed'
 comparisons={}
 for tag,r in runs.items():
  assert all(r['repeat_exact'].values())
  assert all(x['memory']['weight_upload_bytes_since_ready']==0 for x in r['runs'])
  if tag.startswith('original'):continue
  comparisons[tag]={d:next(x['output_tokens'] for x in r['runs'] if x['domain']==d)==next(x['output_tokens'] for x in native['runs'] if x['domain']==d) for d in ['programming','arithmetic']}
 assert all(all(x.values()) for x in comparisons.values())
 # The CLI smoke is also supplied as an ordinary JSON result, independent of logs.
 cli_path=OUT/'vram_cli_smoke.json'
 if cli_path.exists():
  cli=read(cli_path.name);assert [x['profile'] for x in cli['runs']]==['programming','arithmetic']
  assert all(x['memory']['weight_upload_bytes_since_ready']==0 for x in cli['runs'])
 rows=[]
 for tag,label in TAGS:
  r=runs[tag];times=[x['decode_tps'] for x in r['runs']]
  row=dict(tag=tag,label=label,dxgi_local_bytes=r['peak_dxgi_local'],owned_bytes=r['peak_owned'],saving_percent=100*(1-r['peak_dxgi_local']/baseline['peak_dxgi_local']),
   median_tokens_per_second=r['median_decode_tps'],min_tokens_per_second=min(times),max_tokens_per_second=max(times),
   median_first_token_seconds=statistics.median(x['time_to_first_token_s'] for x in r['runs']),median_switch_microseconds=1e6*statistics.median(x['switch_s'] for x in r['runs']),
   cache_allocator=r['runs'][0]['memory'].get('cache_allocator','individual_allocations' if r['config']['cache']!='none' else 'none'))
  rows.append(row)
 summary=dict(date='2026-12-27',status='completed',device='NVIDIA GeForce RTX 4090',driver='621.47',context=512,batch=1,rows=rows,
  cross_codec_generation_exact=comparisons,lossless_vram_extra_saving_bytes=native['peak_dxgi_local']-ans['peak_dxgi_local'],
  lossless_vram_extra_saving_percent=100*(1-ans['peak_dxgi_local']/native['peak_dxgi_local']),
  native_llama_median_tokens_per_second=native_runtime['median_decode_tps'],
  accounting='DXGI calling-process local CurrentUsage snapshots after GPU synchronization; explicit allocation ledger includes both profiles, all caches, KV, maps, tables and scratch. Not a continuous transient-peak sampler.',
  scope='Quantization was already lossy; ANS and switching are lossless relative to those fixed profiles. GPU-resident weights with no weight transfers during requests. Experimental batch-one inference, not a production llama.cpp integration.')
 (OUT/'vram_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
 with (OUT/'vram_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 table='\n'.join(f"| {r['label']} | {r['dxgi_local_bytes']/1e9:.3f} | {r['saving_percent']:.1f}% | {r['median_tokens_per_second']:.3f} | {r['median_first_token_seconds']:.2f} |" for r in rows)
 allocations=ans['runs'][-1]['memory']['allocation_categories']
 names={'compressed_or_native_weights':'Сжатые/исходные веса, включая embedding','page_descriptors':'Описатели ANS-страниц','selectors_ranks_specs':'Селекторы форматов, ранги, спецификации','ANS_tables':'Таблицы декодирования ANS','norm_parameters':'Нормализации','rope_parameters':'Параметры RoPE','precision_patch_native':'Исходные Q4-блоки для математического профиля','patch_descriptors':'Описатели поправок','math_specs':'Спецификации математического профиля','both_adapters_fp16':'Оба LoRA-адаптера FP16','native_scratch':'Буфер распакованных native-блоков','planar_scratch':'Промежуточный буфер байтовых плоскостей','activation_buffers':'Активации и scores attention','activation_half':'Временные FP16-активации','argmax':'Результат argmax','KV_FP32':'KV-кэш FP32, контекст 512'}
 ledger='\n'.join(f'| {names.get(k,k)} | {v:,} | {v/1024**2:.3f} |' for k,v in allocations.items())
 overhead=ans['peak_dxgi_local']-ans['peak_owned'];code_saved=native['loaded']['allocation_categories']['compressed_or_native_weights']-allocations['compressed_or_native_weights']
 cache=runs['mixed_ans_native256_graph'];nocache=runs['mixed_ans_none0_graph']
 cache_gain=100*(cache['median_decode_tps']/nocache['median_decode_tps']-1)
 graph_overhead=nocache['peak_dxgi_local']-ans['peak_dxgi_local']
 prompt_ms=statistics.median(x['timings']['prompt_ms'] for x in native_runtime['runs'])
 unique_qa=quality['rows'][:4]
 report=f'''# Динамическая распаковка LLM непосредственно в VRAM

27 декабря 2026. Реальный запуск на RTX 4090, Windows, драйвер 621.47. Модель: локальная Llama 3.1 8B Instruct Q4_K_M, исходный GGUF 4 920 738 944 байта.

Реализован отдельный исследовательский CUDA-движок: сжатые веса постоянно находятся в VRAM, блоки распаковываются CUDA-ядром перед вычислением, профиль переключается между программированием и арифметикой. Реальная рабочая VRAM уменьшилась с **5,411 до 4,161 ГБ — на {summary['rows'][2]['saving_percent']:.1f}%**. Скорость этого варианта — **{ans['median_decode_tps']:.2f} токена/с**. Цель 30% полной экономии VRAM не достигнута.

Основную экономию даёт уже выполненное смешанное квантование T128/Q2/Q3/Q4. Дополнительное сжатие ANS без потерь экономит лишь **{summary['lossless_vram_extra_saving_bytes']/1e6:.2f} МБ рабочей VRAM**, или **{summary['lossless_vram_extra_saving_percent']:.2f}% относительно смешанной модели без ANS**. Это существенно меньше уменьшения самого потока весов.

## Что именно работает

Все 32 слоя, attention, KV-кэш, нормализации, RoPE, LoRA и выходная проекция исполняются на GPU. CPU выполняет токенизацию и управление запросом. После первоначальной загрузки в каждом тесте зарегистрировано **0 байт передачи весов RAM → VRAM**. При CUDA Graphs передаются только 8 байт состояния «токен, позиция» на шаг; возвращается индекс выбранного токена.

Программный профиль использует базу protected30 и recovery_adapter_r8.gguf. Арифметический профиль использует ту же базу, восстанавливает восемь выбранных участков до исходного Q4 и использует expert_adapter_r8.gguf. Оба адаптера и все поправки одновременно присутствуют в VRAM и включены в расчёт. Переключение меняет выбор поправок/адаптера, без перезагрузки модели. Это восстановление до доступного исходного Q4; исходных FP16-весов для полного восстановления здесь нет.

Автовыбор — простые правила по словам запроса, с явным параметром --profile. Нейтральные запросы получают профиль base. Это ещё не обученный маршрутизатор и не доказанное разделение знаний на независимые области. Смешанная точность применяется к группам в 80 FFN-матрицах; остальные веса сохраняют исходные форматы.

Сжатая копия сохраняется, поэтому освобождение распакованного кэша не требует повторного сжатия неизменённых весов. В проверенной реализации кэш имеет фиксированный бюджет и закрепляет блоки с высоким отношением числа страниц к размеру. Автоматический TTL/LRU и пропуск неактивных экспертов не реализованы: в этой плотной модели все матрицы используются на каждом токене.

## Измеренная память и скорость

ГБ = 10⁹ байт, МиБ = 2²⁰ байт. Контекст 512, batch 1, KV FP32, greedy decoding. Для каждой конфигурации — отдельный процесс, прогрев, два запроса по двум повторениям, каждый генерирует 24 токена. Медиана скорости рассчитана по четырём запросам; непосредственно измеряются 23 шага после первого токена. Это короткие измерения, не статистическое подтверждение небольших различий скорости.

| Конфигурация | VRAM процесса, ГБ | Экономия к исходной в нашем движке | Токенов/с | Первый токен, с |
|---|---:|---:|---:|---:|
{table}

¹ Ранний кэш выделял каждый блок отдельным cudaMalloc. В FP16-кэш-тесте четыре GPU-прогона завершились; затем отказал необязательный внешний Windows-счётчик. Итог восстановлен из сохранённых четырёх измерений, включая DXGI из самого процесса.

² Финальная реализация выделяет один непрерывный буфер кэша 268 435 456 байт. Его заполнение — {cache['runs'][0]['memory']['cache_used']:,} байт. Поэтому сравнивать ранний кэш с этой строкой как чистый эффект CUDA Graphs нельзя: изменился также способ выделения памяти.

Самый компактный вариант — ANS 16 КиБ без дополнительного кэша и Graphs. Страницы 4 КиБ ускоряют распаковку, но увеличивают поток данных и число описателей: вариант занимает {fast['peak_dxgi_local']/1e9:.3f} ГБ, даже чуть больше {native['peak_dxgi_local']/1e9:.3f} ГБ смешанной модели вообще без ANS.

Для сопоставимых конфигураций с Graphs добавление финального native-кэша даёт {cache_gain:.1f}% скорости за {(cache['peak_dxgi_local']-nocache['peak_dxgi_local'])/1e6:.2f} МБ дополнительной VRAM. Сам native-кэш используется обоими профилями. FP16-кэш раннего варианта дал около 1,7% ускорения и не оправдал расход памяти. CUDA Graphs для двух профилей ANS добавили {graph_overhead/1e6:.2f} МБ при ускорении лишь примерно 2%.

Смена готового профиля занимает несколько микросекунд: это только выбор профиля и сброс позиции. **Это не время готовности ответа.** При изменении профиля KV предыдущего запроса не переиспользуется, контекст обрабатывается заново; время первого токена приведено отдельно. Подготовка четырёх графов двух профилей занимает примерно 0,9–1,1 секунды и выполняется до запросов. Первичная загрузка контейнеров также не включена в скорость генерации; её время есть в JSON.

## Полный учёт VRAM для самого компактного варианта

| Данные | Байты | МиБ |
|---|---:|---:|
{ledger}
| Итого явные выделения | {ans['peak_owned']:,} | {ans['peak_owned']/1024**2:.3f} |
| Дополнительная память CUDA/WDDM, выравнивание и прочие расходы процесса | {overhead:,} | {overhead/1024**2:.3f} |
| Всего по DXGI | {ans['peak_dxgi_local']:,} | {ans['peak_dxgi_local']/1024**2:.3f} |

Поток весов уменьшился на {code_saved/1e6:.2f} МБ относительно mixed_native. Но ANS требует двух промежуточных буферов по 24 084 480 байт, таблиц на 9 895 936 байт и описателей страниц. Именно эти расходы съедают большую часть дополнительной экономии.

Память измеряется через DXGI QueryVideoMemoryInfo для самого процесса: local CurrentUsage. CUDA MemGetInfo дополнительно сохранён, но общая занятость GPU всеми приложениями не выдаётся за память модели. В число VRAM включены оба профиля, KV, буферы, кэш и расходы CUDA. Приведён максимум снимков после синхронизации/запросов; это не непрерывная регистрация каждого краткого пика во время инициализации. До загрузки модели собственные расходы CUDA-процесса уже составляли около 363 МБ.

DXGI также показывает около 80 МБ non-local GPU-памяти процесса, отдельно от local VRAM. Это не полная RAM Python-процесса. Токенизатор, JSON-описания и отображения файлов находятся на CPU; общая RAM процесса и файловый кэш ОС здесь не профилировались. Исходная модель и промежуточные контейнеры остаются на диске, но повторных загрузок весов во время запросов нет.

## Проверка корректности

- GPU-декодеры всех пяти форматов совпали с CPU-эталоном FP16. Проверены смешанные селекторы и граничные размеры ANS-страниц.
- Все **767 блоков**, суммарно **3 342 819 586 байт**, побайтно совпали после GPU-распаковки с исходным mixed_native. Проверены отдельно страницы 16 КиБ и 4 КиБ.
- Все шесть плиток, затронутых восемью поправками точности, совпали с эталонными значениями. Для 4 КиБ эталон собран на CPU из native-блоков и исходных Q4-поправок, без большого временного FP16-GGUF.
- Токенизация совпала с 544 сохранёнными эталонными префиксами. В трёх полных forward-проверках совпал первый токен с прежним native-движком.
- В двух запросах по 24 токена все варианты сжатия, кэша и Graphs дали одинаковые последовательности токенов. Во всех 11 конфигурациях повтор после переключения профилей воспроизводится точно.
- Четыре дополнительные короткие задачи дали те же ответы, что native-движок с теми же профилями: {sum(x['exact_text'] for x in unique_qa)}/4 совпадений текста, {sum(x['correct'] for x in unique_qa)}/4 правильных ответов. Один ошибочный ответ был ошибочным и в эталоне. Повтор первого запроса после переключения также совпал.

ANS-распаковка сама по себе не добавила потерь. Уже выполненное тернарное/низкобитное квантование было с потерями. Эти проверки не доказывают сохранение всех способностей в программировании и математике, и не заменяют большой независимый benchmark.

## Сравнение с обычным llama.cpp

Установленный оптимизированный llama.cpp на исходной Q4_K_M показал **{native_runtime['median_decode_tps']:.1f} токена/с**. Логи подтверждают выгрузку 33/33 слоёв на GPU; token embedding также направлен в CUDA0. Контекст 512, KV FP32, flash attention выключен. Медианное время обработки этих коротких префиксов — {prompt_ms:.2f} мс; llama.cpp обрабатывает префикс пакетно, наш прототип последовательно.

Даже наш движок без дополнительного ANS даёт лишь около 4 токенов/с. Поэтому 2,4–3,3 токена/с нельзя считать приемлемой накладной стоимостью к нормальному llama.cpp или готовым ускорением. Значительная часть отставания относится к собственным универсальным вычислительным ядрам, а не только к сжатию. Дополнительная ANS-распаковка в рамках одного и того же прототипа снижает скорость с {native['median_decode_tps']:.2f} до {ans['median_decode_tps']:.2f} токена/с для 16 КиБ, либо до {fast['median_decode_tps']:.2f} для 4 КиБ.

Внешний Windows-счётчик памяти llama.cpp оказался недоступен. Поэтому его полная фактическая VRAM не заявляется и не сравнивается с DXGI нашего процесса. Процент экономии в таблице относится строго к исходной и смешанной модели внутри одного исследовательского движка.

Практический вывод: переключение профилей и распаковка на GPU технически работают. В этой реализации основную экономию даёт смешанная точность; добавлять ANS пока невыгодно по соотношению памяти и скорости. Следующая существенная оптимизация требует слияния декодирования с эффективными quantized GEMV/GEMM, сокращения промежуточных буферов и интеграции в оптимизированный движок. Из текущих измерений нельзя обещать ни 30% полной экономии VRAM, ни сохранение скорости llama.cpp.

## Запуск и воспроизводимость

Архив содержит Python/CUDA/C++-исходники, собранные собственные DLL и sm_89 CUBIN, оба адаптера, фиксированные селекторы, таблицы, тестовые данные и результаты. Большие файлы самой модели, native-кэши и многогигабайтные GPU-контейнеры не вложены: они восстанавливаются из уже имеющейся локальной модели. Полный набор четырёх контейнеров занимает около 16 ГБ на диске, дополнительно нужны временные native-кэши. FP16-копия всей модели для подготовки не нужна.

Проверенная среда: Python 3.13.1, numpy 2.5.3, gguf 0.19.0, tokenizers 0.22.1, torch 2.9.0+cpu, zstandard 0.23.0; DLL CUDA/cuBLAS из локального Ollama; компилятор CUDA 13.2 и MSVC 14.44. GPU PyTorch не требуется. Пути к исходному GGUF и Ollama заданы в work/speculative_full_model.py и work/recovery_cuda.py. Это реализация под данную Llama 8B и RTX 4090, не универсальный загрузчик моделей.

Из корня распакованного проекта в PowerShell:

```powershell
# Собранные собственные DLL/CUBIN уже приложены. При пересборке:
cmd /c work\\vram_build.cmd

# Проверка исходного SHA-256 и восстановление отсутствующих контейнеров:
C:\\Python313\\python.exe -X utf8 work\\vram_prepare.py

# Два запроса, один экземпляр модели, автоматическая смена профиля:
C:\\Python313\\python.exe -X utf8 work\\vram_chat.py --tasks-json outputs\\vram_demo_tasks.json --codec mixed_ans --tokens 48

# Вариант с меньшими страницами и CUDA Graphs:
C:\\Python313\\python.exe -X utf8 work\\vram_chat.py --task "Calculate 15 percent of 240" --profile arithmetic --codec mixed_ans_4k --tokens 48 --graph

# Проверка GPU-декодирования и измерение:
C:\\Python313\\python.exe -X utf8 work\\vram_validate.py --mode mixed_ans_4k --skip-reference
C:\\Python313\\python.exe -X utf8 work\\vram_benchmark.py --mode mixed_ans --cache none --mib 0
```

Проверенный контекст — 512. В коде допускается до 2048, но это не результат теста на длинном контексте. Graphs поддерживают none/native-кэш; FP16-кэш проверялся без Graphs. Нейтральный base-профиль отключает адаптеры, а не возвращает всю исходную модель.

Основные файлы результатов: outputs/vram_summary.json, outputs/vram_results.csv, outputs/vram_runs/*.json, outputs/vram_validation*.json, outputs/vram_profile_quality.json, outputs/vram_native_baseline.json. Все численные выводы выше получены из этих локальных измерений.

Документация механизма измерения: [Microsoft QueryVideoMemoryInfo](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-queryvideomemoryinfo), [DXGI_QUERY_VIDEO_MEMORY_INFO](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info). GPU-запуск: [NVIDIA CUDA Driver API](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html).
'''
 reportpath=OUT/'vram_dynamic_unpacking_report_ru.md';reportpath.write_text(report,encoding='utf8')
 # Previous experiment supplies the fixed adapters/maps and their preparation dependencies.
 previous=OUT/'expert_compression_experiment.zip';files={}
 with zipfile.ZipFile(previous) as z:
  for name in z.namelist():
   if not name.endswith('/'):files[name]=z.read(name)
 for p in ROOT.glob('vram_*'):
  if p.is_file() and p.suffix in ['.py','.cu','.cpp','.cmd','.dll','.cubin']:files['work/'+p.name]=p.read_bytes()
 for name in ['tables.npz','tokenizer.json','original.json','mixed_native.json','mixed_ans.json','mixed_ans_4k.json']:
  p=ROOT/'vram_pack'/name;files['work/vram_pack/'+name]=p.read_bytes()
 for p in OUT.rglob('vram*'):
  if p.is_file() and p.suffix in ['.json','.csv','.md']:files['outputs/'+p.relative_to(OUT).as_posix()]=p.read_bytes()
 for p in (OUT/'vram_runs').glob('*.json'):files['outputs/vram_runs/'+p.name]=p.read_bytes()
 files['README_VRAM.md']=report.encode('utf8')
 for name,data in files.items():
  if name.endswith('.py'):ast.parse(data.decode('utf-8-sig'),filename=name)
 manifest={name:dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest()) for name,data in sorted(files.items())}
 files['VRAM_MANIFEST.json']=json.dumps(manifest,indent=2).encode()
 target=OUT/'vram_dynamic_unpacking_experiment.zip'
 with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for name,data in sorted(files.items()):z.writestr(name,data)
 with zipfile.ZipFile(target) as z:assert z.testzip() is None
 print('VRAM_REPORT_SAVED',reportpath,reportpath.stat().st_size,flush=True)
 print('VRAM_PACKAGE_SAVED',target,target.stat().st_size,len(files),flush=True)
 print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':run()
