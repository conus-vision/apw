"""Produce a reviewable report and reproducibility bundle from measured results."""
import csv
import json
import statistics
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs'
MIB=1024**2

def read(name): return json.loads((OUT/(name+'.json')).read_text(encoding='utf-8'))
def median(timing,key): return timing[key]['median_ms']
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])

def run():
    a=read('acceleration_suite_results')
    graphs=read('graph_pipeline_results')
    perms=read('permutation_experiments')
    profiles=read('original_order_codec_analysis')
    spec=read('full_model_speculation_hybrid4_results')
    assert spec['status']=='completed' and spec['owned_servers_stopped']
    assert all(any('offloaded 4/33' in line for line in lines)
               for lines in spec['backend_log_evidence'].values())
    sections=a['sections']; baseline=median(sections['baseline'],'cublas')
    lines=[
        '# Сжатие весов LLM: ускорения и перестановки без карты',
        'Дата: 27 декабря 2026 года. Локальные измерения на NVIDIA RTX 4090, Windows/WDDM. Все объёмы — МиБ (2²⁰ байт).',
        '## Основной результат',
        'Согласованные перестановки каналов действительно позволяют изменить расположение весов без карты во время инференса. '
        'Но произвольно отсортировать каждую строку матрицы так нельзя: строки используют общие входные каналы. '
        'В проверенных вариантах перестановок выигрыш от прямых дельт без карты не появился.',
        'Самое быстрое из проверенных сжатых представлений — сохранение исходного порядка с компактными кодами значений. '
        'Локальный словарь уменьшил основную FP16-матрицу с 32 до 23,063 МиБ и выполнял умножение за 0,109 мс '
        'против 0,070 мс у cuBLAS. Это результат на весах, восстановленных из Q4_K: оригинальный Q4_K-тензор занимает всего 9 МиБ. '
        'Преимущества перед нативным Q4_K здесь нет. На контрольном неквантованном checkpoint MiniLM словарь увеличил объём.',
        '## Что измерялось',
        '- Основная матрица: `blk.15.attn_q.weight`, Llama 3.1 8B Q4_K_M, 4096×4096 (16 777 216 весов). '
        'Исходный локальный GGUF деквантован и округлён до FP16. Все проверки точности кодеков относятся к этим FP16-битам, '
        'а не к восстановлению оригинальных весов до квантования.\n'
        '- Контроли: синтетические Gaussian FP16 и шесть матриц первого блока MiniLM из локального FP32 safetensors, округлённые до FP16.\n'
        '- CUDA Driver API + NVRTC; собственные kernels и cuBLAS. CUDA PyTorch не использовался. '
        'Драйвер 621.47; Python 3.13.1. DLL берутся из существующих локальных установок.\n'
        '- 13 чередующихся замеров основных режимов; 11 для части серий; 15 для CUDA Graphs. '
        'CUDA events, прогрев, перед измерением проход по 128 МиБ для вытеснения кэша. Таблицы показывают медианы, '
        'сырые результаты содержат p10/p90 и все отсчёты.\n'
        '- Входы одинаковы и представимы в FP16; cuBLAS использует FP16-веса/входы и FP32-накопление. '
        'Собственные kernels дают результаты в заданном допуске относительно cuBLAS; отдельно проверены FP64-эталоны 16 строк. '
        'FP16-веса восстанавливаются побитово. Порядок суммирования может менять младшие биты выходов.\n'
        '- Это рабочая станция с другими приложениями, а не изолированный стенд. Фоновые процессы не останавливались; '
        'небольшие различия в несколько процентов нельзя считать универсальной гарантией. '
        'Время отдельной матрицы не равно времени генерации токена целой LLM.',
        '## 1. Представления без карты координат',
        'Порядок весов сохранён. Словарь хранит FP16-значения и короткие коды на исходных позициях. '
        'Код значения — это не координатная карта, но он тоже занимает место. Вариант «база + остаток» '
        'кодирует старшие и младшие биты упорядоченного FP16-представления без потерь.'
    ]
    rows=[['FP16 cuBLAS','32,000',f'{baseline:.6f}','1,00×']]
    for r in sections['original_order']:
        s=r['stats'];label=f"Словарь, блок {s['block']}" if s['kind']=='local_dictionary' else f"Базы + {s['low_bits']}-битный остаток"
        ms=median(r['timing'],'compressed')
        rows.append([label,f"{s['bytes']/MIB:.3f}",f'{ms:.6f}',f'{ms/median(r["timing"],"cublas"):.2f}×'])
    lines.append(table(['Формат','Данные весов в VRAM, МиБ','Матрица × вектор, мс','Время / cuBLAS'],rows))
    rows=[]
    for p in profiles['profiles']:
        c=p['candidates'];d=next(x for x in c if x['kind']=='local_dictionary' and x['block']==32)
        anchor=next(x for x in c if x['kind']=='anchor_residual' and x['low_bits']==8)
        rows.append([p['name'],p['n'],f"{d['bpw']:.3f}",f"{anchor['bpw']:.3f}"])
    lines.append(table(['Выборка','Число весов','Словарь 32, бит/вес','Базы + остаток 8, бит/вес'],rows))
    lines += [
        'Размеры включают коды, словари/базы, смещения и защитные байты. Общие входные/выходные векторы и память CUDA-контекста '
        'в этой таблице не включены. Результат словаря на Q4 нельзя переносить на произвольные обученные FP16/BF16 модели.',
        '## 2. Более быстрый декодер сортированных дельт',
        'Заменён scan с многочисленными синхронизациями на warp shuffle + короткую межwarp-стадию; '
        'ускорены распаковка и редукция. Сам формат и восстановленные веса сохранены.'
    ]
    rows=[]
    for d in sections['delta_acceleration']:
        t=d['decoder']
        for suffix,label in [('all_vram','Всё в VRAM'),('map_ram','Карта в pinned RAM')]:
            old=median(t,'old_'+suffix);new=median(t,'optimized_'+suffix)
            rows.append([d['block'],label,f'{old:.6f}',f'{new:.6f}',f'{100*(1-new/old):.1f}%'])
    lines.append(table(['Блок','Размещение','До, мс','После, мс','Сокращение времени'],rows))
    lines += ['При карте в RAM выигрыш около 4–5%: расходы обращения к host memory продолжают доминировать. '
              'Когда всё в VRAM, декодер ускоряется заметнее, но карта вместе с данными весов больше исходного FP16-массива.',
              '## 3. Частичное использование RAM',
              'Часть строк вычисляется из обычных FP16-весов в VRAM, другая — из дельт с картой в RAM. '
              'Это частичный offload строк одной матрицы; тест не равнозначен переносу целых слоёв модели на CPU. '
              'Размеры ниже — рассчитанное представление нужных подмассивов и рабочих векторов. '
              'Сам стенд одновременно держит эталонные массивы для сравнения, поэтому это не измерение полного расхода процесса.']
    rows=[]
    for d in sections['delta_acceleration']:
        for r in d['partial_offload']:
            rows.append([d['block'],f"{100*r['ram_row_fraction']:.2f}%",f"{r['logical_vram_bytes']/MIB:.3f}",
                         f"{r['logical_ram_map_bytes']/MIB:.3f}",f"{median(r['timing'],'hybrid'):.6f}"])
    lines.append(table(['Блок','Доля строк с картой в RAM','VRAM, МиБ','Карта RAM, МиБ','Время, мс'],rows))
    lines += ['При offload около 10% строк матрица работает примерно вдвое медленнее простого FP16-kernel, '
              'но экономит всего 1,2–1,7 МиБ из 32 МиБ. Увеличение допустимого размера модели и сохранение скорости '
              'здесь действительно требуют компромисса.',
              '## 4. Предзагрузка, два буфера и CUDA Graphs',
              'Карта копируется из pinned RAM порциями; один поток копирует следующую порцию, другой вычисляет текущую. '
              'Проверены 64, 256 и 1024 строки на порцию. CUDA Graphs фиксируют копирования, зависимости и вычисления, '
              'уменьшая паузы запуска из Python. Время включает передачу карты и итоговую редукцию.']
    rows=[]
    for r in graphs['results']:
        t=r['timing']
        rows.append([r['block'],r['chunk_rows'],f"{r['two_buffers_bytes']/MIB:.3f}",
                     f"{median(t,'graph_sequential'):.6f}",f"{median(t,'graph_overlap'):.6f}",
                     f"{median(t,'graph_direct_mapped'):.6f}"])
    lines.append(table(['Блок','Строк/порция','Добавочные буферы VRAM, МиБ','Последовательно, мс','Перекрытие, мс','Прямой доступ к RAM, graph, мс'],rows))
    lines += ['Лучший режим B=256: около 0,758 мс вместо 0,786 мс у прямого mapped-доступа в той же graph-серии. '
              'При этом нужны дополнительные 8 МиБ VRAM для двух буферов, а суммарное представление с рабочими данными '
              'занимает примерно 27,85 МиБ вместо 19,85 МиБ. Для B=1024 буферы занимают ещё 10 МиБ. '
              'Очень мелкие порции существенно ухудшили время. Большой выигрыш относительно последовательного копирования '
              'не означает столь же большой выигрыш относительно уже работающего прямого доступа.',
              '## 5. Повторное использование весов для нескольких входов',
              'Один проход обрабатывает 1, 2, 4, 8 или 16 входных векторов. Это проверка пропускной способности '
              'для batch/нескольких проверяемых токенов, а не генерация 16 последовательных токенов без зависимостей.']
    rows=[]
    for d in sections['delta_acceleration']:
        for r in d['batch_reuse']:
            ms=median(r['timing'],'mapped_compressed')
            rows.append([d['block'],r['batch'],f'{ms:.6f}',f"{ms/r['batch']:.6f}",f"{median(r['timing'],'cublas'):.6f}"])
    lines.append(table(['Блок','Входов за проход','С картой RAM, всего мс','На вход, мс','cuBLAS, всего мс'],rows))
    lines += ['При B=256 переход от одного к 16 входам повышает пропускную способность примерно в 15 раз '
              'внутри этого сжатого режима. cuBLAS тоже переиспользует веса и остаётся намного быстрее. '
              'Для одного чата пользу определяют число принятых speculative-токенов и стоимость их предложения.',
              '## 6. Speculative decoding на полной локальной модели',
              'Отдельный тест штатного llama.cpp из локальной установки Ollama. Наш кодек в runtime не встроен. '
              'Использован `ngram-simple`: предложение токенов по повторяющимся фрагментам, без отдельной нейросети-черновика. '
              'N=4, M=8, min_hits=1. Сравнение с `none`; 3 повтора каждого режима, порядок чередуется. '
              '64 выходных токена, temperature=0, seed=20261227, cache_prompt=false, context=1024, threads=8. '
              'Логи подтверждают **4 из 33 слоёв на CUDA**, остальные на CPU. Это гибрид CPU/GPU, не полностью GPU-модель. '
              'Полный GPU-тест не запускался: другие приложения занимали около 18 ГиБ VRAM. '
              'Оба созданных тестом сервера остановлены.']
    rows=[];summary=[]
    for case in ('repetitive_positive_control','ordinary_explanation'):
        values={}
        for mode in ('none','ngram-simple'):
            samples=[r for r in spec['samples'] if r['case']==case and r['mode']==mode]
            tps=statistics.median(r['timings']['predicted_per_second'] for r in samples)
            wall=statistics.median(r['wall_seconds'] for r in samples)
            accept=sum(r['timings'].get('draft_n_accepted',0) for r in samples)
            draft=sum(r['timings'].get('draft_n',0) for r in samples)
            rows.append([case,mode,f'{tps:.2f}',f'{wall:.3f}',f'{accept}/{draft}' if draft else '—'])
            values[mode]={'median_tokens_s':tps,'median_wall_s':wall,'accepted':accept,'drafted':draft}
        summary.append({'case':case,**values,'paired_output_identical':spec['paired_output_identical'][case]})
    lines.append(table(['Сценарий','Режим','Генерация, токенов/с','Запрос целиком, с','Принято/предложено'],rows))
    for r in summary:
        lines.append(f"- `{r['case']}`: отношение медиан скорости генерации {r['ngram-simple']['median_tokens_s']/r['none']['median_tokens_s']:.2f}×; "
                     f"совпадение текстов baseline/spec во всех парных повторах: {'да' if r['paired_output_identical'] else 'нет'}.")
    lines += ['Повторяющийся текст специально выбран как благоприятный контроль. Один обычный вопрос не является оценкой '
              'на типичном наборе задач. Если тексты расходятся, сравнение скорости дополнительно зависит от разных продолжений; '
              'качество и точная эквивалентность полной конфигурации этим тестом не доказаны. '
              'Причина расхождения не диагностирована. Результат не доказывает ускорение нашего кодека на полной LLM.',
              'Первый диагностический запуск прошёл на CPU, поскольку CUDA-backend не был загружен. '
              'Его JSON сохранён отдельно как `full_model_speculation_results.json`; в таблице выше он не используется. '
              'Финальный скрипт явно подключает установленный CUDA-backend только для своих дочерних процессов '
              'и проверяет реальный offload в логе. Глобальные настройки системы не менялись.',
              '## 7. Можно ли отсортировать веса и отказаться от карты?',
              'Да, если перестановка допустима для всей связанной части сети. Для блока SwiGLU с матрицей перестановки P:',
              '```text\nG′ = P G\nU′ = P U\nD′ = D P⁻¹\nD′ [SiLU(G′x) ⊙ (U′x)] = D [SiLU(Gx) ⊙ (Ux)]\n```',
              'Можно один раз переписать строки G/U и столбцы D в новом порядке, после чего хранить обычные плотные матрицы '
              'без runtime-карты. Но выбирается одна перестановка общих каналов. Каждую строку D независимо по значениям '
              'она отсортировать не может. Например, порядок, сортирующий [1,100], противоположен порядку для [100,1]. '
              'При входе [2,3] независимая сортировка строк [[1,100],[100,1]] меняет выход [302,203] на [302,302].',
              'Проверен полный блок Llama: G/U имеют размер 14336×4096, D — 4096×14336. '
              'Функциональная проверка использует все каналы в FP64 на одном входе; матричная тождественность относится ко всем входам. '
              'Максимальные ошибки округления приведены ниже. Профили размера считаются на 128 равномерно выбранных строках D '
              '(1 835 008 весов), не на всех байтах всей модели. Перестановки — эвристики, не поиск глобального оптимума.']
    rows=[]
    for p in perms['results']:
        best=min(p['direct_delta_no_map'],key=lambda r:r['bpw'])
        rows.append([p['name'],f"{p['max_abs_ffn_output_difference']:.2e}",f"{best['bpw']:.5f}",f"{p['dictionary32']['bpw']:.5f}"])
    lines.append(table(['Порядок каналов','Макс. ошибка выхода','Прямые дельты без карты, бит/вес','Словарь B32, бит/вес'],rows))
    lines += ['Прямые дельты используют разности упорядоченных FP16-кодов, zigzag, базу на блок и исключения. '
              'Перебраны блоки 64/256/1024 и ширины 0/2/4/6/8/10/12/14/15/16/17 бит. '
              'Лучший результат в проверенных порядках — 16,04691 бит/вес против исходных 16. Экономии нет. '
              'Перестановка отдельных каналов также разрушает локальные повторы Q4 и увеличивает словарь примерно '
              'с 11,51 до 21,93 бит/вес. Перестановка целых групп по 32 сохраняет размер словаря, но не улучшает его.',
              'Формульная перестановка и её обратная проверены на 1024 позициях. Формула позволяет не хранить таблицу, '
              'но простое правило перестановки не может в общем случае отсортировать произвольный массив. '
              'Если кодировать произвольную перестановку параметрами достаточно сложной формулы, информация о порядке '
              'никуда не исчезает. Если разрешить менять веса или переобучать модель, появляются другие способы '
              'упорядочивания, но это уже задача с возможным изменением качества; здесь она не тестировалась.',
              '## Границы результата и практический вывод',
              'Проверены все пять предложенных направлений ускорения и дополнительная идея перестановок. '
              'Это не исчерпывающий перебор всех алгоритмов сжатия и всех возможных GPU-kernels. '
              'Нет обучения новой модели, полноценного интегрированного движка для нашего кодека, нейронного draft-model '
              'или проверки качества на бенчмарках. BF16 и исходные полноразмерные неквантованные LLM не исследованы.',
              'Для этой локальной Q4-модели сохранять нативное компактное представление практичнее, чем разворачивать '
              'его в FP16 и снова сжимать словарём. Для разработки нового lossless-формата наиболее перспективный '
              'из проверенных путей — сохранять исходный порядок, декодировать непосредственно при вычислении '
              'и переиспользовать веса для нескольких входов. Сортировка с большой картой в RAM экономит VRAM, '
              'но исследованные ускорения не устранили её существенные накладные расходы.',
              '## Воспроизведение',
              'Архив содержит исходные Python/CUDA-коды, JSON со всеми замерами, CSV и логи полной модели. '
              'Веса модели и личные кэши не включены. Требуются существующие numpy, gguf, safetensors, '
              'CUDA Driver, NVRTC и cuBLAS, а для полной генерации — локальный llama-server и GGUF. '
              'Пути к локальным checkpoint указаны в скриптах; на другом компьютере их нужно заменить. '
              'Из корня распакованного архива в PowerShell:',
              '```powershell\npython work/analyze_weights.py\npython work/accel_codecs.py\npython work/acceleration_suite.py\n'
              'python work/graph_pipeline_test.py\npython work/permutation_tests.py\n'
              'python work/speculative_full_model.py --gpu-layers 4 --tag hybrid4\npython work/report_acceleration.py\n```',
              'Сначала проверьте доступную RAM/VRAM. Скрипт полной модели создаёт два собственных localhost-сервера '
              'и останавливает их в finally. Остальные процессы не затрагиваются.',
              'Документация загрузки backend: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-backend-reg.cpp . '
              'Все численные выводы выше основаны на приложенных локальных замерах.'
    ]
    report=OUT/'llm_acceleration_report_ru.md';report.write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'acceleration_summary.json').write_text(json.dumps({'speculation':summary,'matrix_baseline_ms':baseline},indent=2),encoding='utf-8')
    csvpath=OUT/'llm_acceleration_timings.csv'
    with csvpath.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['section','configuration','mode','median_ms','p10_ms','p90_ms'])
        def add(section,config,timing):
            for mode,r in timing.items():writer.writerow([section,config,mode,r['median_ms'],r['p10_ms'],r['p90_ms']])
        add('baseline','FP16',sections['baseline'])
        for r in sections['original_order']:add('no_map',json.dumps(r['stats']),r['timing'])
        for d in sections['delta_acceleration']:
            add('decoder',d['block'],d['decoder'])
            for section,field in [('partial_offload','ram_row_fraction'),('pipeline','chunk_rows'),('batch_reuse','batch')]:
                for r in d[section]:add(section,f"B={d['block']};{field}={r[field]}",r['timing'])
        for r in graphs['results']:add('cuda_graph',f"B={r['block']};chunk_rows={r['chunk_rows']}",r['timing'])
    archive=OUT/'llm_acceleration_experiments.zip'
    script_names=['delta_codec.py','analyze_weights.py','cuda_microbench.py','accel_codecs.py','speed_cuda.py',
                  'acceleration_suite.py','graph_pipeline_test.py','permutation_tests.py','speculative_full_model.py','report_acceleration.py']
    result_names=['acceleration_suite_results.json','graph_pipeline_results.json','permutation_experiments.json',
                  'original_order_codec_analysis.json','full_model_speculation_results.json',
                  'full_model_speculation_hybrid4_results.json','acceleration_summary.json',csvpath.name,report.name]
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in script_names:z.write(ROOT/name,'work/'+name)
        for name in result_names:z.write(OUT/name,'outputs/'+name)
        for path in ROOT.glob('spec_server*.log'):z.write(path,'work/'+path.name)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(json.dumps({'report':str(report),'report_bytes':report.stat().st_size,'archive':str(archive),'archive_bytes':archive.stat().st_size,'speculation':summary},indent=2))

if __name__=='__main__':run()
