"""Report mixed-group experiments and CPU lossless decoder tradeoffs."""
import json,csv,zipfile,hashlib
import numpy as np
from speculative_full_model import ROOT,OUT,MODEL
from group_sensitivity_scores import CACHE
from group_mixed_formats import pack_map

REPORT=OUT/'group_mixed_quantization_report_ru.md'
ZIP=OUT/'group_mixed_quantization_experiment.zip'
def load(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def table(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def scores(e,split):return [f"{e['summary'][d][split]['correct']}/{e['summary'][d][split]['n']}" for d in ['programming','arithmetic','general_knowledge']]

def run():
    q=load('group_mixed_quality.json');sz=load('group_mixed_sizes.json');p=load('group_mixed_plans.json');speed=load('group_lossless_decoder_benchmark.json');overlap=load('group_domain_overlap.json')
    uniform=load('group_uniform_controls.json')
    assert q['status']==sz['status']==uniform['status']=='completed'
    assert all(x['name'] in sz['profiles'] for x in p['profiles'])
    old_profiles={x['name']:x for x in load('domain_compression_codec_results.json')['profiles']}
    old=old_profiles['original']['methods'];base=q['baseline'];control=q['fp16_render_control'];selection=q['selection_frozen_before_heldout']
    def rate(typ,method,impl):
        rows=[r for r in speed['rows'] if r['type']==typ and r['method']==method and r['implementation']==impl]
        return sum(r['native_bytes'] for r in rows)/sum(r['decode_median_s'] for r in rows)/1e9
    lines=['# Смешанные тернарные/Q2/Q3/Q4 группы и скорость распаковки\n\n27 декабря 2026.',
      '**Важное исправление протокола.** В предыдущей серии движок добавлял BOS к строке, уже содержащей BOS. Двойной начальный токен влиял на ответы. В этой серии запросы передаются явными списками токенов с ровно одним BOS; проверяется равенство длины списка и числа обработанных токенов. Базовая модель проверена заново. Прежние размеры сжатия остаются верными, но прежние баллы качества не используются в этих сравнениях.',
      '## Что сделано',
      f'Выбор формата теперь происходит для каждой группы из 256 весов. Исследовано **{p["groups"]:,} групп**, то есть {p["groups"]*256:,} весов в 80 исходных Q4_K-матрицах FFN. Остальные тензоры исходного Llama 3.1 8B Q4_K_M сохранены. Форматы: T128 (−s/0/+s, два FP16-масштаба на 256 весов), Q2_K, Q3_K, исходный Q4_K. Это повторное квантование уже имеющегося Q4, без FP16-оригинала и без дообучения.',
      'Для 48 калибровочных запросов собраны вторые моменты входных активаций отдельно по программированию, арифметике и общей фактологии. Для gate/up учтены производная SwiGLU и нормы столбцов следующей down-матрицы. Ошибка каждой альтернативы взвешивается этими величинами и нормируется на энергию исходного выхода FFN. Это локальная факторизованная оценка чувствительности, не полный градиент ошибки задачи и не доказанная локализация знаний.',
      'Расчёт активаций проверен против штатного движка: совпал первый предсказываемый токен на всех 48 запросах при одинаковых списках токенов. Для испытания смешанных форматов их веса разворачиваются в отдельный GGUF с FP16 в изменяемых тензорах. Контроль с одним лишь таким разворачиванием проверен отдельно, чтобы отделить изменение численного представления от дополнительного квантования.',
      table(['Контроль','Код: калибровка','Арифметика: калибровка','Факты: калибровка','Потерянные правильные защищённые ответы, оба набора'],[
        ['Исходный GGUF']+scores(base,'calibration')+[0],['Только FP16-разворачивание']+scores(control,'calibration')+[control['quality_gate']['protected_regressions_total']]]),
      '## Реальные размеры',
      'Все проценты ниже относятся к исходному полному файлу 4 920 738 944 байта. Учтены неизменённые тензоры, масштабы, карты выбора формата, описания сегментов, таблицы вероятностей и индексы. Длины получены фактическим кодированием, а не только расчётом энтропии. Для каждой группы побитово проверены восстановленные нативные данные и выбор формата; соответствие детерминированному FP16-разворачиванию проверено отдельно. В первых профилях дополнительно сравнивались все развёрнутые FP16-значения.',
      table(['Профиль','Цель','Zstd-3: экономия','Байт-плоскости + Zstd-9','Контекстный rANS','Размер rANS, GB'],[
        [a['name'],f'{a["target_saving_pct"]:.0f}%']+[f'{sz["profiles"][a["name"]]["methods"][m]["saving_pct"]:.2f}%' for m in ['raw_zstd3','planes_zstd9','context_rans']]+[f'{sz["profiles"][a["name"]]["methods"]["context_rans"]["bytes"]/1e9:.3f}'] for a in p['profiles']]),
      'T128 во всех вариантах хранится с байтовой перегруппировкой и Zstd-9; названия столбцов обозначают кодек остальных форматов. Частотные таблицы rANS фиксированы. Из-за выборки групп фактический размер может отличаться от цели планировщика, использовавшего средние расходы предыдущей серии.',
      table(['Профиль','T128','Q2','Q3','Q4','Сжатая карта форматов, MB'],[
        [a['name']]+[f'{100*x:.2f}%' for x in a['group_fractions']]+[f'{sz["profiles"][a["name"]]["methods"]["context_rans"]["selector_bytes"]/1e6:.3f}'] for a in p['profiles']]),
      'Доли относятся к исследуемым группам FFN, а не ко всем параметрам модели. Несжатая карта использует 2 бита на группу (примерно 4,59 MB для всей исследуемой части). Остатки для точного восстановления исходного Q4 не сохраняются: дополнительное квантование намеренно с потерями; последующее кодирование — без потерь относительно выбранных групп.',
      '## Калибровочная проверка',
      'Защищаются программирование и арифметика: не допускается ни одной потери ранее правильного ответа, даже если общий балл сохраняется благодаря новым правильным ответам. Для фактологии допустимое снижение среднего балла — до 25 процентных пунктов. protected — максимум чувствительности двух защищённых областей; domain_ratio дополнительно отдаёт предпочтение группам с более высокой относительной чувствительностью фактологии; mse_control не использует статистику задач.',
      table(['Профиль','Код /16','Арифметика /16','Факты /16','Потеряно правильных: код + арифметика','Прошёл оба контроля'],[
        [a['name']]+scores(q['calibration'][a['name']],'calibration')+[q['calibration'][a['name']]['quality_gate']['protected_regressions_total'],
        'да' if q['calibration'][a['name']]['quality_gate']['accepted_by_config'] and q['calibration'][a['name']]['gate_vs_render_control']['accepted_by_config'] else 'нет'] for a in p['profiles']]),
      f'Выбор, зафиксированный до обращения к отложенному набору: {selection}. Если ни один вариант не проходит калибровку, на отложенном наборе проверяются заранее объявленный protected30 и самый мягкий protected08; не выбирается победитель по отложенным результатам.',
      '## Новые отложенные задания',
      'Новые 96 заданий на английском языке: по 32 на каждую область. Они зафиксированы до испытания смешанных кандидатов и не участвовали в сборе активаций и распределении битов. Это небольшой набор коротких точных ответов, а не широкий benchmark программирования или математических рассуждений. Программирование проверяется короткими фрагментами Python, математика — арифметическими задачами. Калибровочные 48 заданий происходят из предыдущих опытов. В фактологической части есть один вопрос о квадратном корне, поэтому границы областей не полностью чистые; набор после получения результатов не менялся.',
      table(['Профиль','Код /32','Арифметика /32','Факты /32','Потеряно ранее правильных: код + арифметика'],[
        ['Исходный GGUF']+scores(base,'heldout')+[0],['Только FP16-разворачивание']+scores(control,'heldout')+[sum(control['quality_gate']['metrics'][d]['heldout']['lost'] for d in ['programming','arithmetic'])]]+
        [[name]+scores(e,'heldout')+[e['quality_gate']['protected_regressions_total']] for name,e in q['heldout'].items()]),
      'Все ответы приложены. Проверка строгая: изменения формата ответа также могут влиять на балл. Положительный результат на таком наборе не гарантировал бы сохранение всей области знаний; отрицательные переходы показывают конкретные случаи, где требование уже нарушено.',
      'Ручная проверка регрессий protected30 по коду: среди 16 потерянных ответов есть один с правильным конечным числом и дополнительным выводом словаря, не принятым строгой проверкой. Остальные случаи включают неверные числа, строки и списки. Поэтому падение нельзя объяснить только оформлением. Критерий оценки после получения ответов не менялся. Арифметика улучшилась в сумме с 22 до 25, но потеряла два ранее правильных ответа и приобрела пять новых; это не сохранение всех исходных ответов.',
      '## Контроль с единым форматом FFN',
      'Для тех же 80 тензоров заново проверены Q3_K и Q2_K с исправленным протоколом. Это заранее определённые контрольные варианты, без подбора по новому отложенному набору. Их реальные размеры сжатия взяты из предыдущего полного кодирования; качество измерено заново. Нативные контроли используют обычные GGUF-ядра, смешанные варианты — проверенное выше FP16-разворачивание.',
      table(['Контроль','Экономия с rANS','Код /32','Арифметика /32','Факты /32','Потеряно ранее правильных: код + арифметика'],[
        [name,f'{old_profiles["ffn32_q"+name[-1]]["methods"]["context_rans"]["saving_vs_original_pct"]:.2f}%']+scores(e,'heldout')+
        [sum(e['quality_gate']['metrics'][d]['heldout']['lost'] for d in ['programming','arithmetic'])] for name,e in uniform['profiles'].items()]),
      'При цели 30% чувствительность улучшила калибровочные баллы относительно выбора только по MSE: код 4→7 из 16, арифметика 3→7 из 16. Но оба варианта не прошли критерий сохранения ответов. На новых заданиях смешанный protected30 хуже единого Q2 по коду (6 против 10), лучше по арифметике (25 против 18), при чуть большей экономии. Это показывает компромисс, а не успешную изоляцию фактологических знаний.',
      '## Насколько различаются чувствительные группы',
      table(['Пара областей','Ранговая корреляция оценки Q2-ошибки'],[
        ['Код — арифметика',f'{overlap["spearman_Q2_error"][0][1]:.4f}'],['Код — фактология',f'{overlap["spearman_Q2_error"][0][2]:.4f}'],['Арифметика — фактология',f'{overlap["spearman_Q2_error"][1][2]:.4f}']]),
      f'Выборка {overlap["samples"]:,} групп. Высокая корреляция указывает на значительное совпадение важных групп в этой оценке. Это объяснительная гипотеза для трудности изоляции потерь, а не доказательство, что знания невозможно разделить другим методом. Текущая оценка использует активации запросов и локальные ошибки, а не полный вклад группы в правильность сгенерированного ответа.',
      '## Сжатие без потерь с учётом распаковки',
      'Сравнение форматов на исходном GGUF из предыдущей полномодельной серии; скорости заново измерены последовательно на CPU на трёх реальных матрицах каждого формата. Пять измеряемых повторов после двух прогревов, включая CRC, выделение выхода и обратные преобразования; без дискового ввода-вывода. Параллельные испытания качества/размеров запущены после завершения этого замера.',
      table(['Кодек','Экономия полного исходного GGUF','Q4: GB/s','Q2: GB/s','Q3: GB/s'],[
        ['Обычный Zstd-3',f'{old["raw_zstd3"]["saving_vs_original_pct"]:.2f}%']+[f'{rate(t,"raw_zstd3","reference"):.3f}' for t in ['Q4_K','Q2_K','Q3_K']],
        ['Байт-плоскости + Zstd-9, оптимизированный',f'{old["planes_zstd9"]["saving_vs_original_pct"]:.2f}%']+[f'{rate(t,"planes_zstd9","tiled_native"):.3f}' for t in ['Q4_K','Q2_K','Q3_K']],
        ['Контекстный rANS, оптимизированный',f'{old["context_rans"]["saving_vs_original_pct"]:.2f}%']+[f'{rate(t,"context_rans","fused_native"):.3f}' for t in ['Q4_K','Q2_K','Q3_K']]]),
      'Для rANS двоичный поиск символа заменён таблицей, а декодирование объединено с восстановлением нативной упаковки Q2/Q3/Q4. Для байтовых плоскостей добавлен перенос по небольшим плиткам, лучше использующий CPU-кэш. Сжатые потоки не изменились. Дополнительная рабочая память декодера: таблицы Q4 1 MiB, Q2 256 KiB, Q3 64 KiB; они выводятся из уже сохранённых частот, а не требуют отдельного места в архиве.',
      f'На Q4 ускорение rANS составило {rate("Q4_K","context_rans","fused_native")/rate("Q4_K","context_rans","reference"):.2f}×, обратной байтовой перегруппировки вместе с распаковкой — {rate("Q4_K","planes_zstd9","tiled_native")/rate("Q4_K","planes_zstd9","reference"):.2f}×. Однако rANS всё ещё существенно медленнее. По текущим CPU-замерам байтовая перегруппировка + Zstd-9 — наиболее интересный компромисс размера и времени; обычный Zstd предпочтительнее при приоритете задержки, rANS — при приоритете минимального объёма. Это не универсальное ранжирование всех кодеков.',
      'Скорости в таблице относятся к фрагментам соответствующего типа, проценты — к полному исходному файлу; время распаковки всей модели не измерялось. Это не GPU-скорость и не токены/с. Сжатый групповой формат ещё не используется напрямую в GPU-ядрах LLM. Большой FP16-GGUF служит только для проверки качества, поэтому размеры архивного представления нельзя объявлять фактически занятой VRAM.',
      '## Основание и ограничения метода',
      '[AWQ](https://arxiv.org/html/2306.00978v5) показывает важность статистики активаций при выборе чувствительных весов. [Task-Circuit Quantization](https://arxiv.org/html/2504.07389v2) использует влияние квантования и градиентную значимость для задач. Здесь реализован собственный упрощённый локальный критерий: эти статьи не воспроизведены, а их опубликованные результаты не приписываются нашему эксперименту.',
      'Не проводились дообучение, оптимизация исходных FP16-весов, полноценная оценка градиентов конечной задачи или восстановление качества после квантования. Тернарное представление — наше групповое приближение, не checkpoint Bonsai. Отсутствие результата около 30% с сохранением защищённых ответов в этой серии не доказывает невозможность такого результата после иной калибровки или обучения.',
      '## Воспроизведение',
      'Для пересчёта в отдельной копии каталога сначала запустить domain_compression_profiles.py без --quality: он подготовит нативные кэши Q2/Q3. Далее: group_quant_questions.py, group_activation_calibration.py, group_quality.py, group_sensitivity_scores.py, run_group_pipeline.py, group_uniform_controls.py, report_group_mixed.py. Скрипты с возобновлением пропускают уже записанные результаты: для повторного полного измерения следует использовать отдельный каталог outputs, сохранив нужные исходные таблицы и конфигурации. Архив содержит готовые результаты для проверки без повторного запуска моделей.',
      'Нужны Python, numpy, scipy, torch, gguf, zstandard, brotli, psutil, тот же локальный checkpoint, нативные библиотеки Ollama и Windows DLL-декодеры. Пути к checkpoint и движку задаются в speculative_full_model.py и связанных исходниках. C-исходники и использованные DLL приложены; новый декодер собирался MinGW GCC с -O3 -shared. Для текущих чисел сохранены частотные таблицы, моменты активаций, список вопросов, распределения форматов и ответы. Оригинальные веса, промежуточные массивы ошибок и развёрнутый GGUF в архив не включены. Все экспериментальные изменения происходят в отдельных файлах; исходный blob не редактируется.',
      'Файл work/group_mixed_trial.gguf — развёрнутая последняя испытанная конфигурация, а не готовая сжатая модель для повседневного использования.'
    ]
    passed=[name for name,e in q['heldout'].items() if e['quality_gate']['accepted_by_config'] and q['calibration'][name]['quality_gate']['accepted_by_config']]
    conclusion=f'**Итог:** прошедшие требование сохранения защищённых ответов на калибровке и отложенном наборе: {passed or "ни одного"}. '
    target=sz['profiles']['protected30']['methods']['context_rans']['saving_pct']
    conclusion+=f'Профиль protected30 занял на {target:.2f}% меньше исходного полного GGUF; его качество и потери показаны ниже. Результат около 30% нельзя считать достигнутым с сохранением программирования и арифметики, если профиль не прошёл обе проверки.'
    lines.insert(2,conclusion)
    REPORT.write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    packed={a['name']:np.frombuffer(pack_map(np.load(CACHE/(a['name']+'.ids.npy'))),np.uint8) for a in p['profiles']}
    np.savez_compressed(OUT/'group_mixed_selection_maps.npz',**packed)
    with (OUT/'group_mixed_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['profile','codec','bytes','saving_pct','calibration_protected_regressions','heldout_protected_regressions'])
        for a in p['profiles']:
            name=a['name']
            for m,v in sz['profiles'][name]['methods'].items():w.writerow([name,m,v['bytes'],v['saving_pct'],q['calibration'][name]['quality_gate']['protected_regressions_total'],q['heldout'].get(name,{}).get('quality_gate',{}).get('protected_regressions_total','not evaluated')])
    files={}
    with zipfile.ZipFile(OUT/'domain_lossy_compression_experiment.zip') as previous:
        for name in previous.namelist():
            if name.startswith('work/'):files[name]=previous.read(name)
    for path in ROOT.glob('group_*.py'):files['work/'+path.name]=path.read_bytes()
    for name in ['mixed_decode_fast.py','mixed_decode_fast.c','mixed_decode_fast.dll','run_group_pipeline.py','report_group_mixed.py']:
        files['work/'+name]=(ROOT/name).read_bytes()
    for path in OUT.glob('group_*'):
        if path.suffix in ('.json','.npz','.csv','.md') and 'progress' not in path.name:files['outputs/'+path.name]=path.read_bytes()
    for name in ['domain_compression_frequency_tables.npz','domain_compression_codec_results.json','domain_compression_source_verification.json','domain_sensitive_results.json','domain_precision_results.json','domain_quantization_profile_strict.json']:
        files['outputs/'+name]=(OUT/name).read_bytes()
    with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,data in sorted(files.items()):
            assert not name.endswith(('.gguf','.bin'));z.writestr(name,data)
    with zipfile.ZipFile(ZIP) as z:assert z.testzip() is None
    print('GROUP_REPORT_READY',REPORT.stat().st_size,ZIP.stat().st_size,len(files),flush=True)

if __name__=='__main__':run()
