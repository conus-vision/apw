"""Summarize measured adapter recovery, byte budget, and lossless stages."""
import json,hashlib,zipfile
from pathlib import Path
import numpy as np,zstandard as zstd
from speculative_full_model import ROOT,OUT,MODEL
from group_mixed_formats import pack_map

def load(name):return json.loads((OUT/name).read_text(encoding='utf8'))
def table(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])

def run():
    train=load('recovery_training.json');quality=load('recovery_quality.json');sizes=load('group_mixed_sizes.json');stages=load('recovery_compression_stages.json')
    assert train['status']==quality['status']=='completed'
    adapter=OUT/'recovery_adapter_r8.gguf';raw=adapter.read_bytes();packed=zstd.ZstdCompressor(level=9).compress(raw)
    assert zstd.ZstdDecompressor().decompress(packed)==raw
    packed_path=OUT/'recovery_adapter_r8.gguf.zst';packed_path.write_bytes(packed)
    source=MODEL.stat().st_size;base_bytes=sizes['profiles']['protected30']['methods']['context_rans']['bytes']
    budget=dict(original_bytes=source,base_compressed_bytes=base_bytes,adapter_gguf_bytes=len(raw),adapter_zstd9_bytes=len(packed),
        total_with_uncompressed_adapter=base_bytes+len(raw),total_with_compressed_adapter=base_bytes+len(packed),
        total_saving_pct=100*(1-(base_bytes+len(raw))/source),total_compressed_saving_pct=100*(1-(base_bytes+len(packed))/source),
        adapter_sha256=hashlib.sha256(raw).hexdigest(),adapter_lossless_roundtrip=True,
        scope='Complete frozen mixed-base representation plus a standalone GGUF adapter, including adapter headers. Expanded evaluation GGUF is not the compact runtime format.')
    (OUT/'recovery_size_budget.json').write_text(json.dumps(budget,indent=2))
    prof=quality['profiles'];names={'original':'Исходная Q4_K_M','mixed30':'Смешанная, до обучения','recovered':'Смешанная + обученный LoRA'}
    def result_rows(cohort,domains):
        rows=[]
        for name,e in prof.items():
            row=[names[name]]
            for d in domains:
                r=e['summary'][cohort][d];row.append(f'{r["correct"]}/{r["n"]}')
            row.append(sum(e['paired'][cohort][d]['lost'] for d in ['programming','arithmetic']))
            rows.append(row)
        return rows
    fresh_lost=sum(prof['recovered']['paired']['fresh_test'][d]['lost'] for d in ['programming','arithmetic'])
    old_lost=sum(prof['recovered']['paired']['previous_heldout'][d]['lost'] for d in ['programming','arithmetic'])
    assessment=quality['recovery_assessment']
    dataset=load('recovery_dataset.json');counts={s:sum(q['split']==s for q in dataset['questions']) for s in ['train','dev','test']}
    lines=['# Восстановление программирования и арифметики после смешанного квантования\n\n27 декабря 2026.',
      f'**Измеренный размер:** сжатая база и несжатый FP16-адаптер вместе занимают {budget["total_with_uncompressed_adapter"]/1e9:.4f} GB: экономия **{budget["total_saving_pct"]:.2f}%** относительно исходного GGUF. При дополнительном Zstd для адаптера — {budget["total_compressed_saving_pct"]:.2f}%. В итоговый размер включены все обученные коэффициенты и их метаданные.',
      f'**Критерий сохранения исходных ответов:** на новом тесте потеряно {fresh_lost} ранее правильных защищённых ответов, на прежнем отложенном наборе — {old_lost}. Полное восстановление по этому строгому критерию '+('подтверждено только в рамках этих небольших тестов.' if fresh_lost+old_lost==0 else 'не достигнуто; прирост общего балла не отменяет эти регрессии.'),
      f'По менее строгому критерию среднего балла код и арифметика восстановлены до исходного уровня на обоих наборах: {"да" if assessment["aggregate_protected_accuracy_restored_on_both_sets"] else "нет"}. Изменение фактологической точности: снижение на {100*assessment["general_knowledge_accuracy_drop"]:.2f} процентных пункта; в прежний бюджет потерь до 25 пунктов {"укладывается" if assessment["general_knowledge_within_previous_25pp_budget"] else "не укладывается"}.',
      '## Как обучали',
      'Исходная модель — локальная Llama 3.1 8B Instruct Q4_K_M, 4 920 738 944 байта. Зафиксированы прежние 18 350 080 групп формата T128/Q2_K/Q3_K/Q4_K в 80 FFN-матрицах: карта, тернарные масштабы и нативные коды не изменялись. Для каждой матрицы обучены две низкоранговые матрицы A и B ранга 8, добавляющие поправку B·A. Attention, embeddings, выходная проекция и нормировки не обучались.',
      f'Обучено {train["trainable_parameters"]:,} параметров. Две эпохи, {len(train["steps"])} шагов AdamW, пакет 8, максимальная скорость обучения 0,001 с прогревом и косинусным снижением. Целевая функция — cross entropy только по токенам правильного ответа и окончания ответа. Это настоящее сквозное обучение адаптеров по ответам, не только подбор весовых остатков или локальная регрессия.',
      f'Обучающих заданий {counts["train"]} (поровну код/арифметика), отдельный набор выбора версии — {counts["dev"]}, новый тест — {counts["test"]}. Python-ответы вычислены исполнением сгенерированных коротких фрагментов; арифметические ответы получены формулами. Точные тексты вопросов не пересекаются между наборами или с прошлыми вопросами. Семейства шаблонов между наборами общие: это проверка на новых входных данных знакомых типов задач, а не широкий тест программирования и математических рассуждений.',
      f'Выбор версии сделан только по минимальной ошибке на отдельном наборе из 64 примеров. Исходный NLL: {train["baseline_dev_nll"]:.5f}; выбранный: {train["selected_dev_nll"]:.5f}. Итоговый тест и прежние отложенные ответы не участвовали в выборе версии.',
      table(['Шаг','Ошибка на наборе выбора версии','Размер NPZ, MB'],[[c['step'],f'{c["dev_nll"]:.5f}',f'{c["bytes"]/1e6:.3f}'] for c in train['checkpoints']]),
      'В среде установлен CPU-only PyTorch; установка CUDA-пакета и WSL недоступны из-за ограничений доступа. Для линейных операций и передачи градиентов через замороженные матрицы использованы уже установленные CUDA/cuBLAS DLL. Остальные операции, автоматическое дифференцирование адаптеров и AdamW работают через CPU PyTorch. GPU-буферы освобождаются после обучения. Эта реализация исследовательская и не претендует на оптимальную скорость.',
      f'Проверки прямого прохода и градиента замороженного линейного слоя прошли. До обучения первый предсказанный токен совпал со штатным движком на {train["reference_validation"]["top1"]}/{train["reference_validation"]["n"]} контрольных запросов. Обучение и выбор версии заняли {train["elapsed_s"]/60:.1f} мин без учёта подготовки данных и последующей проверки качества.',
      '## Новые задания: 48 по программированию и 48 по арифметике',
      table(['Модель','Код /48','Арифметика /48','Потеряно ранее правильных защищённых ответов'],result_rows('fresh_test',['programming','arithmetic'])),
      '## Прежний отложенный набор: сопоставимость с предыдущим экспериментом',
      table(['Модель','Код /32','Арифметика /32','Фактология /32','Потеряно ранее правильных защищённых ответов'],result_rows('previous_heldout',['programming','arithmetic','general_knowledge'])),
      'Все ответы и попарные переходы приложены. Проверка строгая, оформление может влиять на балл. Используются свободные ответы, без принудительного выбора вариантов. Исправленный протокол сохраняет ровно один BOS. Прежний набор известен из предыдущей серии, поэтому отдельно показан новый тест. Фактология контролируется прежними 32 вопросами и не входит в обучение; это ограниченная проверка побочного влияния.',
      'Для итоговых ответов адаптер экспортирован в GGUF FP16 и подключён штатным флагом --lora. Адаптер не сливался с базой и не переквантовывался; его тензоры побитово проверены после экспорта. Качество измерено нативным GPU-движком с теми же параметрами генерации для исходной, смешанной и дообученной моделей.',
      '## Что происходит со сжатием без потерь',
      'Да, смешанное квантование меняет распределения кодов и потому может улучшить последующее сжатие без потерь. Однако прежние 29,97% уже были суммой обоих этапов в смысле последовательного изменения размера. Повторно прибавлять к ним весь выигрыш архиватора нельзя.',
      table(['Этап','Размер, GB','Экономия относительно исходного файла'],[
        ['Исходный GGUF',f'{source/1e9:.4f}','0%'],
        ['Смешанные нативные группы и карта, до энтропийного кодека',f'{stages["profiles"]["protected30"]["native_mixed_estimate_bytes"]/1e9:.4f}',f'{stages["profiles"]["protected30"]["quantization_saving_pct"]:.2f}%'],
        ['Затем байтовые плоскости + Zstd',f'{sizes["profiles"]["protected30"]["methods"]["planes_zstd9"]["bytes"]/1e9:.4f}','28,88%'],
        ['Затем контекстный rANS',f'{base_bytes/1e9:.4f}','29,97%'],
        ['rANS-база + обученный адаптер GGUF',f'{budget["total_with_uncompressed_adapter"]/1e9:.4f}',f'{budget["total_saving_pct"]:.2f}%']]),
      'Промежуточный размер до энтропийного кодека рассчитан по полным нативным блокам, масштабам, 2-битной карте и исходному заголовку; мелкие различия заголовков собственного контейнера в этой промежуточной оценке опущены. Размеры после кодирования и размер адаптера измерены по реально сериализованным байтам.',
      table(['Кодек','Сжатие исходного GGUF без потерь','Дополнительное сжатие после смешанного квантования, приблизительно'],[
        ['Zstd-3','1,85%',f'{stages["profiles"]["protected30"]["codecs"]["raw_zstd3"]["additional_lossless_saving_pct"]:.2f}%'],
        ['Байтовые плоскости + Zstd-9','4,09%',f'{stages["profiles"]["protected30"]["codecs"]["planes_zstd9"]["additional_lossless_saving_pct"]:.2f}%'],
        ['Контекстный rANS','5,51%',f'{stages["profiles"]["protected30"]["codecs"]["context_rans"]["additional_lossless_saving_pct"]:.2f}%']]),
      'Таким образом, в этом конкретном распределении дополнительные возможности архиватора выросли умеренно: основной выигрыш обеспечило снижение точности. Так как база при обучении заморожена, её сжимаемость не изменилась. Новые расходы — только адаптер. При изменении самих кодов или масштабов потребовалось бы заново измерять весь архив.',
      '## Ограничения и использование',
      'Результаты не доказывают сохранение всей области знаний. Небольшие синтетические задачи, общий набор шаблонов, короткие ответы и одна модель существенно ограничивают выводы. Исходная Q4-модель не проходила такое же дообучение: улучшение относительно неё может включать специализацию на этих типах задач, а не только компенсацию квантования. Не обучались полноразмерные веса и не проводилась оптимизация размещения битов одновременно с обучением. Нативный GGUF-адаптер предназначен именно для профиля protected30; подключение к исходному Q4 даёт другую модель.',
      'Смешанная база по-прежнему разворачивается в большой вспомогательный FP16-GGUF для обучения и нативной проверки качества. Компактное представление не интегрировано в GPU-ядра. Размер 3,4–3,5 GB — это измеренный размер хранения базы и поправок, не измеренное потребление VRAM. Скорость генерации со сжатыми блоками здесь не проверялась.',
      'Подход соответствует общей идее обучения низкоранговых поправок поверх замороженных квантованных весов: [QLoRA](https://arxiv.org/abs/2305.14314). [LQ-LoRA](https://arxiv.org/html/2311.12023v2) также исследует совместное представление низкого ранга и квантованной части. Здесь собственный формат T128/Q2/Q3/Q4 и упрощённый учебный эксперимент; результаты этих статей не приписываются нашим измерениям.',
      'Для воспроизведения в отдельном каталоге: восстановить базу через recovery_rebuild_base.py из того же локального исходного blob, подготовить токены recovery_data.py, запустить recovery_train.py, затем recovery_native.py и recovery_report.py. Удалять готовые результаты при повторе не требуется: используйте отдельную копию каталога outputs и сохраните исходные конфигурации/карту. Для готового адаптера обучение повторять не нужно: после восстановления базы используйте group_mixed_trial.gguf и параметр --lora outputs/recovery_adapter_r8.gguf. Пути движка заданы в speculative_full_model.py; CUDA-библиотеки берутся из установки Ollama. В архив не входят базовые веса и развёрнутая модель.'
    ]
    report=OUT/'mixed_quantization_recovery_report_ru.md';report.write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    ids=np.load(ROOT/'group_quant_cache/protected30.ids.npy');np.savez_compressed(OUT/'recovery_base_selection.npz',packed=np.frombuffer(pack_map(ids),np.uint8),groups=np.array(len(ids)))
    files={}
    with zipfile.ZipFile(OUT/'group_mixed_quantization_experiment.zip') as old:
        for name in old.namelist():
            if name.startswith('work/'):files[name]=old.read(name)
    for path in ROOT.glob('recovery_*.py'):files['work/'+path.name]=path.read_bytes()
    for path in OUT.glob('recovery_*'):
        if path.suffix in ['.json','.npz','.gguf']:files['outputs/'+path.name]=path.read_bytes()
    for name in ['group_mixed_plans.json','group_mixed_sizes.json','group_source_verification.json','group_quant_questions.json','domain_sensitive_results.json','domain_compression_codec_results.json','domain_compression_frequency_tables.npz']:
        files['outputs/'+name]=(OUT/name).read_bytes()
    files['outputs/'+report.name]=report.read_bytes()
    archive=OUT/'mixed_quantization_recovery_experiment.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,content in sorted(files.items()):z.writestr(name,content)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print('RECOVERY_REPORT_READY',budget,report.stat().st_size,archive.stat().st_size,flush=True)

if __name__=='__main__':run()
