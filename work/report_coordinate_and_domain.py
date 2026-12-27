"""Measured coordinate compression and task-sensitive lossy quantization report."""
import ast,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;OUT=ROOT/'outputs'
def load(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def num(n):return f'{n:,}'.replace(',',' ')

def run():
    co=load('q4_coordinate_results.json');reorder=load('q4_coordinate_reordering_results.json');mix=load('q4_coordinate_mixture_results.json')
    domain=load('domain_sensitive_results.json');edge=load('q4_coordinate_edge_tests.json');aggressive=load('domain_precision_results.json');repeat=load('domain_repeatability_results.json');strict=load('domain_strict_profile_results.json')
    assert all(r['status']=='completed' for r in (co,reorder,mix,domain,aggressive,strict));assert edge['status']=='passed'
    assert repeat['status']=='completed'
    gate=load('domain_quality_gate_results.json');assert gate['status']=='completed' and gate['regression_test_passed']
    baseline=domain['baseline'];chosen=domain['combined_profile'];control=domain['comparison_profile']
    src=sum(m['source_bytes'] for m in reorder['matrices'])
    basebytes=sum(next(r['bytes'] for r in m['results'] if r['name']=='baseline_self_fit') for m in reorder['matrices'])
    groupedbytes=sum(next(r['bytes'] for r in m['results'] if r['name']=='grouped_variance16') for m in reorder['matrices'])
    old=load('q4_matrix_tree_stream_results.json')
    budgets=domain['profile']['maximum_calibration_accuracy_drop']
    heldpass=all((baseline['summary'][d]['heldout']['correct']-chosen['summary'][d]['heldout']['correct'])/baseline['summary'][d]['heldout']['n']<=budgets[d] for d in budgets)
    text=['# Формулы, перестановки и квантование под выбранные задачи','',
      '27 декабря 2026 года. Локальная Llama 3.1 8B Instruct Q4_K_M; Windows, RTX 4090.','',
      '**Два разных результата.** Перегруппировка весов дала небольшой дополнительный выигрыш без потерь. '
      'Для сжатия с потерями реализован и проверен пилот выбора областей и степени квантования: '
      'области задают ограничения качества, а точность назначается общим блокам модели по измеренной чувствительности. '
      'Готовых непересекающихся «участков знаний» в этих экспериментах не найдено.','',
      '## Сжатие без потерь: координаты и перераспределение','',
      'Проверены 36 конфигураций на выборках из всех 193 Q4_K-тензоров и всех 32 слоёв: '
      'линейные и квадратичные формулы, периодические битовые функции координат, отдельные формулы для семейств матриц '
      'и пространственных участков, распределения групп по координатам, обучаемые деревья разбиений. '
      'Из 36 конфигураций две — контрольные. В каждой из трёх непересекающихся выборок '
      f'{num(co["weights_per_split"])} весов. Параметры и координаты выбранных блоков включены в размер.','',
      'Предсказывается локальная группа среди 16 возможных исходных Q4-кодов. Сохранённые параметры квантования '
      'переводят её в числовое значение. Проверен как вариант только с координатами, так и вариант с уже доступными '
      'декодеру параметрами Q4. Формулы не получают исходные значения при декодировании.','',
      r'$$q_i=(\widehat q(l,r,c;\theta)+e_i)\bmod 16.$$','',
      'Все коэффициенты предсказания представлены целыми числами с фиксированной точкой. '
      'Для вероятностных формул используется распределение вида p(q|контекст,участок), '
      'а таблицы для кодера выводятся из сохранённых коэффициентов. Восстанавливаются исходные байты Q4, включая масштабы и минимумы.','',
      'На независимой выборке лучший новый вариант — небольшое дерево вероятностей — сэкономил несколько сотен байт в потоке весов, '
      'но после включения параметров оказался на 93 байта больше контроля. На отложенной выборке — на 89 байт больше. '
      'Прямые полиномиальные предсказания также не улучшили общий размер.','',
      'Затем статистика строк и столбцов была подстроена под предсказание. '
      'Строки и столбцы группировались по среднему значению и разбросу кодов относительно наиболее вероятного значения; '
      'проверены 4 и 16 классов, комбинации этих признаков, линейные и квадратичные формулы вероятностей после группировки. '
      'Карты классов оплачены. Отдельно проверены реальные стабильные перестановки строк с полной обратной картой.','',
      '| Полная матрица | Контроль, байт | Группировка по разбросу, байт | Дополнительная экономия |',
      '|---|---:|---:|---:|']
    for m in reorder['matrices']:
        b=next(r for r in m['results'] if r['name']=='baseline_self_fit');g=next(r for r in m['results'] if r['name']=='grouped_variance16')
        text.append(f'| {m["name"]} | {num(b["bytes"])} | {num(g["bytes"])} | {num(b["bytes"]-g["bytes"])} байт |')
    text+=['',f'Всего: {num(src)} исходных байта → {num(groupedbytes)} байта. '
           f'Экономия выросла с {100*(1-basebytes/src):.6f}% до {100*(1-groupedbytes/src):.6f}%, '
           f'то есть на {(basebytes-groupedbytes)/src*100:.6f} процентного пункта ({num(basebytes-groupedbytes)} байта). '
           'Это измерение трёх матриц, 176 160 768 весов, а не всей модели.','',
           'Выбор разных формул для отдельных фрагментов тоже реализован: на каждом фрагменте сравнивается реальная длина потока, '
           'сохраняется номер победителя, оплачиваются все предложенные модели. На всех трёх матрицах каждый фрагмент выбрал '
           'тот же вариант группировки по разбросу. Смесь увеличила размер из-за дополнительных параметров и селекторов.','',
           'В down-матрице сортировка строк по разбросу сама по себе сэкономила 7115 байт после учёта карты; '
           'сортировка по среднему с последующим полиномом дала расширение. Перестановка может помочь формуле, '
           'но её стоимость должна окупиться. В этом наборе выигрыш оказался небольшим.','',
           f'Дополнительно пройдено {edge["roundtrips"]} проверок восстановления, включая разные границы фрагментов, '
           'вероятностные полиномы, карты групп, перестановки и смесь формул. '
           f'Синтетическая матрица с настоящей формулой, скрытой перестановкой строк, сжалась с '
           f'{num(edge["synthetic_positive_control"]["source_bytes"])} до {num(edge["synthetic_positive_control"]["bytes"])} байт '
           f'({edge["synthetic_positive_control"]["saving_pct"]:.2f}%). Это контроль реализации, не результат на реальной модели.','',
           f'Прежние {old["results"]["matrix_tree"]["saving_pct"]:.6f}% для всей Q4-части остаются результатом предыдущего полного прохода. '
           'Новые проценты нельзя напрямую прибавлять к ним: изменились формат, таблицы, размер фрагментов и состав данных. '
           '30% дополнительного сжатия Q4 без потерь не получено.','',
           '## Сжатие с потерями под области знаний','',
           'Выбран пилотный профиль: защищать программирование и арифметику, допустить снижение фактических общих знаний. '
           'Исходная модель уже Q4_K_M: это дополнительное квантование её значений, а не квантование исходного FP16-чекпойнта. '
           'Перевод обратно в более высокую битность не восстановил бы уже потерянную информацию.','',
           'Разделение проводится эмпирически. Восемь групп по четыре последовательных слоя FFN поочерёдно '
           'переводились из Q4_K в Q3_K. Менялись только Q4_K-тензоры FFN выбранных слоёв; '
           'исходные Q6_K, attention, embeddings и остальные тензоры сохранялись. '
           'Для самой перспективной группы дополнительно проверен Q2_K. Q3_K и Q2_K — имена форматов, '
           'в их реальный размер уже входят параметры квантования.','',
           'Пилот использует 96 собственных коротких вопросов: по 32 на программирование, арифметику и фактические знания. '
           'В каждой области 16 вопросов калибровочные и 16 отложенные. Вопросы англоязычные; русский язык в этом пилоте не оценивался. '
           'Код оценивается по точному выводу, арифметика — по конечному числу, '
           'фактические ответы — по нормализованному имени/термину с ограниченными эквивалентными формами. '
           'Дополнительно измеряется изменение распределения вероятностей четырёх ответов на тот же вопрос. '
           'Это вспомогательная чувствительность, не самостоятельная мера знаний.','',
           'Сначала проверен измерительный протокол на исходной модели. Принудительный однотокенный ответ буквой '
           'показал слабые результаты на вычислениях; для основной оценки использованы свободные короткие ответы. '
           'Даже в этом режиме базовая модель решила только 16 из 32 задач по программированию и 17 из 32 по арифметике. '
           'Сохранение её результата не означает высокое абсолютное качество.','',
           'Калибровка отдельных областей FFN: положительное падение — хуже исходной модели, отрицательное — лучше на этом маленьком наборе.','',
           '| Регион | Формат | Уменьшение всего GGUF | Падение: код | Падение: арифметика | Падение: общие знания |',
           '|---|---|---:|---:|---:|---:|']
    for a in domain['ablations']:
        s=a['sensitivity'];text.append(f'| {a["regions"][0]} | Q{a["bits"]}_K | {a["quantization"]["saving_pct"]:.3f}% | '
          f'{s["programming"]["accuracy_drop"]*100:+.2f} п.п. | {s["arithmetic"]["accuracy_drop"]*100:+.2f} п.п. | {s["general_knowledge"]["accuracy_drop"]*100:+.2f} п.п. |')
    text+=['','## Итоговый профиль и независимая проверка','',
           'Регионы выбирались только по калибровочным вопросам. Предпочтение — вариантам, не ухудшившим '
           'точность защищаемых областей, затем меньшему изменению их распределения ответов. '
           'После объединения выбранных регионов модель повторно проверялась целиком, поскольку эффекты квантования не обязаны складываться.','',
           'Выбраны: '+', '.join(chosen['regions'])+'.','',
           f'Реальный размер всего GGUF: {num(baseline["file_bytes"])} → {num(chosen["file_bytes"])} байт. '
           f'Уменьшение — **{chosen["quantization"]["saving_pct"]:.3f}%**. '
           'Сюда включены все тензоры и метаданные. Дополнительный lossless-кодек из первой части здесь не применялся.','',
           '| Модель | Код: отложенные | Арифметика: отложенные | Факты: отложенные |',
           '|---|---:|---:|---:|']
    for label,r in [('Исходная',baseline),('Выбранный профиль Q3_K',chosen),('Те же регионы, Q2_K',aggressive),('Профиль с большей калибровочной чувствительностью',control)]:
        cells=[f'{r["summary"][d]["heldout"]["correct"]}/{r["summary"][d]["heldout"]["n"]}' for d in ('programming','arithmetic','general_knowledge')]
        text.append('| '+label+' | '+' | '.join(cells)+' |')
    text+=['',f'Дополнительный тест степени сжатия: те же выбранные регионы переведены в Q2_K без нового выбора по отложенным вопросам. '
           f'Размер всего файла — {num(aggressive["file_bytes"])} байт, уменьшение {aggressive["quantization"]["saving_pct"]:.3f}%. '
           'Качество этого варианта приведено отдельной строкой; более сильное сжатие не считается автоматически подходящим профилю.', '',
           ('Заданные ограничения по точности пройдены на отложенном наборе для профиля Q3_K.' if heldpass else
                '**На отложенном наборе заданные ограничения не пройдены. Этот профиль нельзя считать подтверждённым сохранением защищаемых способностей.**'),'',
           'Контрольный профиль выбирался по большей чувствительности на калибровке; отложенные ответы при его выборе не использовались. '
           'Число четырёхслойных регионов совпадает, но число Q4-тензоров и размер файла могут различаться. '
           'Это не строгое сравнение при одинаковом байтовом бюджете.','',
           ('Повтор исходной модели подтвердил одинаковую правильность всех 96 ответов.' if repeat['same_correctness_for_all_questions'] else
            'Повтор исходной модели изменил правильность некоторых ответов: '+', '.join(repeat['changed_correctness_ids'])+'. Небольшие различия профилей необходимо рассматривать с учётом этой нестабильности.'), '',
           '**Ограничение достоверности:** 16 отложенных задач на область недостаточно для вывода о сохранности всей области знаний. '
           'Один ответ меняет показатель на 6,25 процентного пункта. Возможные улучшения отдельных ответов после квантования '
           'не доказывают общее улучшение модели. Нужны более крупные независимые наборы, генерация кода с выполнением тестов '
           'и смешанные междисциплинарные задачи. Это рабочий исследовательский механизм и первые измерения, не готовая гарантия качества.','',
           '## Отдельные регрессии и взаимодействие блоков','',
           'Равный суммарный балл может скрывать потерянные правильные ответы. У Q2_K на отложенном наборе '
           'одна ранее правильная задача по программированию и две по арифметике стали ошибочными; '
           'другие ответы улучшились и компенсировали счёт. Поэтому равенство баллов не означает сохранение всех решений. '
           'У первого Q3_K-профиля на отложенном наборе защищаемых регрессий не было, '
           'но на калибровочном наборе потерялась одна ранее правильная арифметическая задача при том же суммарном балле.','',
           'Добавлен более строгий критерий maximum_protected_regressions. По нему выбраны регионы, '
           'которые по отдельности не теряли ни одного ранее правильного защищаемого ответа на калибровке: '
           +', '.join(strict['regions'])+'. После их объединения результат повторно измерен.','',
           f'Размер уменьшился на {strict["quantization"]["saving_pct"]:.3f}%, но объединение не прошло ограничения: '
           f'на отложенных задачах код — {strict["summary"]["programming"]["heldout"]["correct"]}/16, '
           f'арифметика — {strict["summary"]["arithmetic"]["heldout"]["correct"]}/16, '
           f'факты — {strict["summary"]["general_knowledge"]["heldout"]["correct"]}/16. '
           'Потерялись одна ранее правильная задача по коду и две по арифметике. '
           '**Этот вариант отклонён как профиль сохранения защищаемых задач.** '
           'Влияния разных регионов взаимодействуют: хороший результат отдельных изменений не гарантирует хороший результат их сочетания.','',
           'Строгая проверка добавлена в ходе разработки, и прежний отложенный набор использован повторно. '
           'Это диагностическая проверка взаимодействий, не новый независимый тест. '
           'Полностью изолировать потери только в выбранной области в этом пилоте не удалось.','',
           'Реализован машинно проверяемый контроль ограничений: domain_quality_gate.py. '
           'Он отдельно считает общий балл, потерянные правильные ответы и новые правильные ответы. '
           'При нулевом допуске к регрессиям защищаемых примеров на обоих наборах ни один из трёх комбинированных профилей '
           'не проходит: первоначальный Q3_K теряет один защищаемый пример на калибровке, '
           'Q2_K и второе сочетание теряют также отложенные защищаемые примеры. '
           'Это явно отражено в domain_quality_gate_results.json; варианты не устанавливаются как рабочая модель.','',
           '## Что можно выбирать в механизме','',
           'В конфигурации доступны protected_domains, relaxed_domains, requested_quantization (Q3_K или Q2_K) '
           'и maximum_calibration_accuracy_drop для каждой области. Дополнительный maximum_protected_regressions '
           'ограничивает число потерянных ранее правильных ответов. Параметр --profile читает пользовательский JSON; '
           '--list-domains показывает поддерживаемые наборы. Сейчас подготовлены программирование, арифметика и общие фактические знания. '
           'Для новой области требуется её калибровочный и независимый проверочный набор.','',
           'В текущем пилоте выбирается одна степень дополнительного квантования для допускающих потери регионов. '
           'Полный интерфейс назначения нескольких степеней сразу нескольким областям потребует оптимизации по перекрывающимся '
           'чувствительностям и повторной проверки комбинированных назначений. Нельзя трактовать запрос «история — 2 бита» '
           'как точное соответствие между темой и отдельным тензором.','',
           '## Сохранность файлов и воспроизводимость','',
           'Исходный GGUF читался без записи. Выборочное квантование выполнено нативной функцией GGML; '
           'новый GGUF собирается с исходными байтами каждого невыбранного тензора. После каждой сборки '
           'проверяются типы и побитное совпадение всех невыбранных тензоров. '
           'Пробный штатный CLI-конвертер был отвергнут до основных измерений, поскольку изменил и невыбранные тензоры.','',
           'Модели запускались по одной через отдельные серверы llama.cpp на 127.0.0.1 с CUDA. '
           'Созданные тестовые серверы завершены; пользовательские процессы и настройки Ollama не изменялись. '
           'Скорость генерации и пиковая VRAM в этой серии не сравнивались. '
           'Рабочий файл domain_trial.gguf — последний отклонённый комбинированный эксперимент, а не новая рабочая модель.','',
           'Архив содержит код, конфигурацию, вопросы, ответы, размеры, чувствительности и агрегированные модели кодеков. '
           'Исходные и квантованные многогигабайтные веса, их кеши и исполняемые файлы Ollama не включены. '
           'Команды и требования приведены в README.txt.','',
           '## Как это соотносится с идеей «ценной информации»','',
           'LLM может предлагать и подбирать уникальные для модели программы сжатия. Проверяемый критерий — '
           'размер программы с параметрами, карты и точных ошибок. Если разрешены потери, критерием становится '
           'размер при заданных проверяемых ограничениях качества. Семантическая малозначимость веса и предсказуемость '
           'его точных битов — разные свойства. Поэтому удаление «неважного» нельзя автоматически считать lossless.','',
           'Мотивация квантования по чувствительности согласуется с [AWQ](https://arxiv.org/html/2306.00978v5): '
           'важность каналов оценивается по активациям, а не только по величинам весов. '
           'Для MoE [MxMoE](https://proceedings.mlr.press/v267/duanmu25a.html) распределяет точность с учётом '
           'чувствительности блоков, активации экспертов и аппаратной стоимости. '
           'Эти работы не дают гарантии, что знания одной темы лежат в отдельной группе параметров. '
           '[Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) '
           'показывает на упрощённых моделях возможность перекрывающихся признаков; перенос конкретных выводов на большую LLM требует проверки.','']
    report=OUT/'weight_compression_and_domain_quantization_report_ru.md';report.write_text('\n'.join(text),encoding='utf-8')
    starts=['q4_coordinate_experiment.py','q4_coordinate_reordering.py','q4_coordinate_mixture.py','test_q4_coordinate_codec.py',
            'domain_sensitive_experiment.py','domain_precision_followup.py','domain_repeatability.py','domain_strict_profile.py','domain_quality_gate.py','domain_native_quantize.py','report_coordinate_and_domain.py']
    pending=[ROOT/'work'/n for n in starts];files=set()
    while pending:
        p=pending.pop()
        if p in files:continue
        files.add(p)
        for node in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'))):
            mods=([node.module] if isinstance(node,ast.ImportFrom) and node.module else [a.name for a in node.names] if isinstance(node,ast.Import) else [])
            for mod in mods:
                candidate=p.parent/(mod.split('.')[0]+'.py')
                if candidate.is_file():pending.append(candidate)
    for stem in ('q4_dynamic_rans','q4_rans','q4_grammar'):
        files.update(ROOT/'work'/(stem+suffix) for suffix in ('.c','.dll'))
    names=['q4_coordinate_results.json','q4_coordinate_reordering_results.json','q4_coordinate_mixture_results.json','q4_coordinate_edge_tests.json',
           'q4_coordinate_models.json','q4_coordinate_selected.json','q4_global_statistics_tables.npz','q4_groups_masks_environment.json',
           'q4_matrix_tree_stream_results.json','domain_sensitive_results.json','domain_quantization_questions.json','domain_quantization_profile.json',
           'domain_native_probe_results.json','domain_precision_results.json','domain_repeatability_results.json','domain_strict_profile_results.json','domain_quantization_profile_strict.json','domain_quality_gate_results.json']
    files.update(OUT/n for n in names);files.update(OUT.glob('*weight_coordinate_models.json'));files.add(report)
    readme='''Windows x64 research reproduction; native model weights NOT included.
Keep work/ and outputs/ side by side. Existing model path: work/search_channel_groups.py and work/speculative_full_model.py.
Inference/quantization uses the user's installed Ollama llama-server.exe and ggml-base.dll; change EXE in speculative_full_model.py for another install.
Dependencies: outputs/q4_groups_masks_environment.json. DLLs in work/ can be rebuilt with gcc -O3 -shared.
Lossless coordinate series:
python work/test_q4_coordinate_codec.py
python work/q4_coordinate_experiment.py
python work/q4_coordinate_reordering.py
python work/q4_coordinate_mixture.py
Domain-sensitive lossy series (creates a private 5 GB trial model and quantized tensor caches; does NOT modify source):
python work/domain_sensitive_experiment.py --list-domains
python work/domain_sensitive_experiment.py --profile outputs/domain_quantization_profile.json
python work/domain_precision_followup.py
python work/domain_repeatability.py
python work/domain_strict_profile.py
python work/domain_quality_gate.py
python work/report_coordinate_and_domain.py
The default profile protects programming/arithmetic and relaxes general knowledge; requested_quantization may be Q3_K or Q2_K.
Domain preferences constrain measured quality. They do not identify exclusive semantic weight regions.
The final domain_trial.gguf is the rejected strict-profile combination, NOT a production model or replacement.
All experiment streams and native unselected tensors are validated byte-for-byte. Lossy selected tensors are intentionally changed.
Small pilot datasets do not establish broad domain retention. See report for calibration/holdout limitations.
'''
    archive=OUT/'weight_compression_and_domain_quantization_experiment.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):z.write(p,p.relative_to(ROOT).as_posix())
        z.writestr('README.txt',readme)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None and not any(n.endswith(('.gguf','.bin','.npy')) for n in z.namelist())
    print(json.dumps({'report':str(report),'archive':str(archive),'files':len(files),'archive_bytes':archive.stat().st_size,
                      'coordinate_gain_bytes':basebytes-groupedbytes,'domain_saving_pct':chosen['quantization']['saving_pct'],'domain_holdout_budget_pass':heldpass},indent=2))

if __name__=='__main__':run()
