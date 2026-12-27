"""Report bounded search results without extrapolating ideal sorted storage."""
from pathlib import Path
import json,csv,zipfile
import numpy as np
import gguf
from search_channel_groups import ROOT,OUT,MODEL

LABELS={
 'original':'Исходный порядок','random_control':'Случайный контроль',
 'one_row_sort_overfit_control':'Сортировка по одной строке',
 'channel_energy':'Энергия по 64 строкам','balanced_kd_down64':'Сбалансированное KD-разбиение',
 'balanced_two_means_down64':'Иерархические два кластера, 64 строки',
 'balanced_projection_down64':'Иерархические случайные проекции',
 'balanced_two_means_joint192':'Совместная кластеризация G/U/D, 192 координаты',
 'balanced_two_means_joint192_normalized':'Совместная кластеризация с нормировкой',
 'preserve_groups32_cluster_groups':'Кластеризация целых исходных групп по 32',
 'balanced_two_means_down64_refined':'Кластеризация + локальный поиск обменов',
 'energy_all4096':'Энергия по всем 4096 строкам',
 'balanced_two_means_all4096':'Кластеризация по всем 4096 строкам',
 'balanced_two_means_all_weights_projection192':'Проекции всех весов G/U/D + кластеризация',
 'exact_numeric_bytes_all4096':'Локальный поиск по точному числу байтов, все строки'}

def table(headers,rows):
 return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                  ['| '+' | '.join(map(str,row))+' |' for row in rows])
def m32(rows):return next(m for m in rows if m['block']==32)

def run():
 r=json.loads((OUT/'channel_group_search_results.json').read_text())
 v=json.loads((OUT/'channel_group_search_validation.json').read_text())
 assert r['status']=='completed'
 assert all(x['size_formula_exact'] and x['restored_weight_bits_exact'] for x in v['stream_roundtrips'])
 assert all(x['validation']['allclose'] and x['validation']['inverse_permutation_weight_bits_exact'] for x in r['full_tensor'])
 full=r['full_tensor'];original=next(x for x in full if x['name']=='original')
 row_major=r['gate_up_row_major'];mib=2**20
 fixed_gu_code=sum(x['code_base_bytes'] for x in row_major.values())
 fixed_gu_dictionary=sum(x['dictionary_bytes'] for x in row_major.values())
 original_total=original['down']['code_base_bytes']+fixed_gu_code
 best=min(full,key=lambda x:x['down']['code_base_bytes'])
 best_total=best['down']['code_base_bytes']+fixed_gu_code
 clustering=next(x for x in full if x['name']=='balanced_two_means_all4096')
 clustering_total=clustering['down']['code_base_bytes']+fixed_gu_code
 selected_row=next(x for x in r['screening'] if x['name']=='one_row_sort_overfit_control')
 baseline_row=next(x for x in r['screening'] if x['name']=='original')
 reader=gguf.GGUFReader(MODEL)
 native=[{'tensor':t.name,'type':t.tensor_type.name,'bytes':t.n_bytes} for t in reader.tensors
         if t.name in ['blk.15.ffn_gate.weight','blk.15.ffn_up.weight','blk.15.ffn_down.weight']]
 summary={'candidate_count_llama':len(r['screening']),'full_ffn_candidates':len(full),
          'numeric_scheme_full_down_best_bytes':min(x['down']['best_numeric_bytes'] for x in full),
          'original_fp16_ffn_bytes':3*58720256*2,
          'original_code_base_ffn_bytes':original_total,'best_code_base_ffn_bytes':best_total,
          'best_code_base_permutation':best['name'],'saved_by_best_permutation_bytes':original_total-best_total,
          'saved_by_best_permutation_percent':100*(1-best_total/original_total),
          'saved_by_all_weight_clustering_bytes':original_total-clustering_total,
          'full_ffn_max_absolute_validation_error':max(x['validation']['max_abs_output_difference'] for x in full),
          'native_gguf_tensors':native}
 (OUT/'channel_group_search_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 text=[
 '# Поиск перестановок каналов для групп близких весов',
 '27 декабря 2026. Проверены согласованные перестановки нейронов, сохраняющие математическое вычисление блока. '
 'Карта исходного порядка во время вычисления не нужна. Это ограниченный экспериментальный поиск, а не доказательство невозможности более сильного алгоритма.',
 '## Результат',
 f"Проверены **{len(r['screening'])} вариантов порядка** на Llama и **6 вариантов** на независимом контрольном MiniLM. "
 'Крупные группы близких значений, которые дали бы сжатие на десятки или сотни раз без координатной карты, не получены. '
 'Сама функция блока сохраняется: максимум ошибки в FP64 для проверенных полных блоков Llama '
 f"составил {summary['full_ffn_max_absolute_validation_error']:.2e}; обратная перестановка вернула все исходные FP16-биты весов.",
 'В буквальной численной схеме **вес = база + точный масштаб × целый остаток** новые перестановки не уменьшили '
 'полную матрицу D ниже исходных 112 МиБ FP16. В более компактной схеме на основе упорядоченных FP16-кодов '
 'небольшая экономия есть уже без перестановки; дополнительный выигрыш от изменения порядка оказался очень мал.',
 f"При группах по 32, фиксированном построчном хранении G/U и кодовой схеме для всех трёх матриц: "
 f"{original_total/mib:.6f} → {best_total/mib:.6f} МиБ. Лучшая проверенная перестановка экономит "
 f"**{original_total-best_total:,} байт ({summary['saved_by_best_permutation_percent']:.5f}%)**. "
 'Это сортировка по одной строке, которая улучшает в основном эту строку. '
 f"Кластеризация по всем 4096 строкам даёт только {original_total-clustering_total:,} байт дополнительной экономии "
 'для того же формата. Эти цифры не означают выигрыш по отношению к нативному GGUF.',
 '## Почему проверка устроена так',
 'Предыдущий идеальный эксперимент разрешал независимо отсортировать все числа и выбросить информацию о связях. '
 'Здесь порядок должен быть допустим для реальной сети. Для SwiGLU использовано тождество:',
 '```text\nG′ = G[p, :]\nU′ = U[p, :]\nD′ = D[:, p]\nD′ (SiLU(G′x) ⊙ U′x) = D (SiLU(Gx) ⊙ Ux)\n```',
 'Один и тот же порядок p применяется к строкам G/U и столбцам D. Его можно применить заранее к весам. '
 'Восстанавливать старую нумерацию нейронов при инференсе не требуется. '
 'Однако эта одна перестановка должна одновременно подходить всем строкам D; независимо отсортировать каждую строку она не может.',
 '## Данные и критерии',
 '- Локальная Llama 3.1 8B Q4_K_M, FFN блока 15. G/U: 14336×4096, D: 4096×14336. '
 'Всего 176 160 768 весов, 336 МиБ FP16. GGUF деквантован и округлён до FP16. '
 'Все проверки без потерь относятся к этим FP16-весам, не к checkpoint до квантования.\n'
 '- Для первой серии порядок выбирался по 64 случайным строкам D; следующие 128 непересекающихся строк служили контрольной выборкой. '
 'Кандидаты также оценивались на одной выбранной строке и на совместных признаках G/U/D.\n'
 '- Затем отдельно выполнена кластеризация по всем 4096 координатам D. Ещё один вариант использует проекции '
 'всех весов G/U/D в 192 признака. Для этих вариантов первая и вторая выборки — только описательные срезы, '
 'а не независимые контрольные данные: все строки участвовали в подборе.\n'
 f"- Группы 16/32/64/128/256 исследованы на выборках. Для {len(full)} кандидатов измерены все элементы трёх полных матриц при B=32. "
 'Число 32 — общий размер для полной сравнительной серии, не заявленный глобально оптимальный размер группы.\n'
 '- Проверены два варианта размещения: G/U остаются построчными, либо у всех трёх матриц соседними '
 'в памяти становятся скрытые каналы. Изменение размещения само по себе не является выигрышем от перестановки.\n'
 '- Основные порядки выбирались эвристически по близости векторов и диапазонам групп. Размеры всех представлений '
 'измерялись отдельно. Первая локальная доработка минимизирует сумму логарифмов диапазонов. '
 'Дополнительная серия минимизирует непосредственно число байтов численной схемы на всех 4096 строках. '
 'Оба поиска локальные и не являются глобальной оптимизацией.',
 '## Какие алгоритмы реализованы',
 '1. Сортировка по энергии каналов — по выборке и по всем строкам.\n'
 '2. Сбалансированное KD-разбиение по координате с наибольшим разбросом.\n'
 '3. Рекурсивная кластеризация на две равные по ёмкости группы до листьев по 32 канала.\n'
 '4. Сбалансированные разбиения случайными проекциями.\n'
 '5. Совместная кластеризация по G/U/D, в исходном и нормированном масштабе.\n'
 '6. Сохранение исходных групп по 32 и перестановка групп целиком.\n'
 '7. Локальный поиск обменов каналов между группами: '
 f"{r['refinement']['proposals']:,} предложений, {r['refinement']['accepted']:,} принятых улучшений обучающего критерия.\n"
 '8. Контроли: исходный порядок, случайная перестановка и сортировка по одной строке.\n'
 f"9. Прямой поиск по числу байтов на всех строках: {r['exact_byte_local_search']['proposals']:,} предложений, "
 f"{r['exact_byte_local_search']['accepted']:,} принятых обменов, экономия потока D {r['exact_byte_local_search']['saved_bytes']:,} байт. "
 'Итоговый размер с общим заголовком дополнительно проверен независимым проходом по полной матрице.',
 '## Кодеки и подсчёт служебных данных',
 '- **Численная база:** FP16-база, показатель точного двоичного масштаба, ширина упакованного остатка. '
 'Остатки точно описывают разность с базой. Если группа не сжимается, её веса хранятся как raw16; '
 'есть и fallback всей матрицы в raw16.\n'
 '- **Кодовая база:** обратимо преобразуем FP16-биты в численно упорядоченные целые коды, '
 'храним минимальный код группы и точные целые остатки. Это отдельная побитовая схема, '
 'не обычное вычитание чисел FP16.\n'
 '- **Локальный словарь:** значения FP16 и коды их выбора на исходных местах. '
 'Нужен для проверки, не разрушает ли новая перестановка уже существующее сжатие.\n'
 '- Во всех размерах учтены общий 16-байтный заголовок, 64-битные смещения строк, '
 'однобайтовые теги групп, базы/масштабы/словари, целочисленная упаковка и округление до байтов. '
 'Координатной карты нет. Быстрый произвольный доступ к отдельной группе потребовал бы сканирования тегов '
 'в строке или дополнительного индекса; его нет в приведённых размерах.',
 '## Подбор на 64 строках и контроль на остальных',
 'В таблице B=32. Диапазон нормирован на стандартное отклонение соответствующей строки. '
 'Меньший диапазон означает более близкие веса внутри группы.'
 ]
 rows=[]
 for x in r['screening']:
  a=m32(x['train']);b=m32(x['held_out'])
  rows.append([LABELS[x['name']]+(' †' if x.get('fit_uses_all_rows') else ''),
   f"{a['mean_group_range_divided_by_row_std']:.4f}",f"{b['mean_group_range_divided_by_row_std']:.4f}",
   f"{b['numeric_base_bpw']:.4f}",f"{b['code_base_bpw']:.4f}",f"{b['dictionary_bpw']:.4f}"])
 text.append(table(['Порядок','Диапазон, подбор','Диапазон, контроль','Численная база, бит/вес','Кодовая база, бит/вес','Словарь, бит/вес'],rows))
 text += ['† Подбор использует все строки; этот столбец для таких вариантов не является независимым контролем.',
          'Для кластеризации с локальной доработкой диапазон на обучающих строках уменьшился, '
          'но на непересекающихся строках этого выигрыша нет. Это показывает, почему сортировка '
          'по небольшому числу координат может создавать ложное впечатление успеха.',
          '## Полные матрицы',
          'Размеры ниже относятся ко всей D (112 МиБ FP16). Для численной схемы показан её поток '
          'до fallback всей матрицы: если он больше 112 МиБ, формат выберет обычный FP16.']
 rows=[]
 for x in full:
  d=x['down'];rows.append([LABELS[x['name']],f"{d['numeric_base_bytes']/mib:.6f}",
     f"{d['code_base_bytes']/mib:.6f}",f"{d['dictionary_bytes']/mib:.6f}",
     f"{x['validation']['max_abs_output_difference']:.2e}"])
 text.append(table(['Порядок','Численная база, МиБ','Кодовая база, МиБ','Словарь, МиБ','Ошибка полного FFN, FP64'],rows))
 text += [f"Исходный порядок уже позволяет словарному кодеку сжать D до {original['down']['dictionary_bytes']/mib:.2f} МиБ. "
          'Перестановка отдельных каналов увеличивает этот размер примерно до 139–148 МиБ, поскольку разрушает '
          'локальные повторы. Это не новая потеря качества: значения остаются теми же, но хранить их становится дороже.',
          'Вариант с сохранением групп по 32 не разрушает это свойство, но и не уменьшает размер таких групп. '
          'Для групп большего размера результаты есть в JSON; утверждения о глобальном оптимуме не делаются.',
          'Для всего блока сравнение размещений в кодовой схеме выглядит так:']
 rows=[]
 for x in full:
  layout1=x['down']['code_base_bytes']+fixed_gu_code
  layout2=sum(x[k]['code_base_bytes'] for k in ['down','gate_hidden_contiguous','up_hidden_contiguous'])
  rows.append([LABELS[x['name']],f'{layout1/mib:.6f}',f'{layout2/mib:.6f}'])
 text.append(table(['Порядок','G/U построчно, МиБ','Все скрытые каналы рядом, МиБ'],rows))
 text += ['## Независимый контроль MiniLM',
          'Взят локальный неквантованный FP32 safetensors и округлён до FP16. '
          'Проверен первый FFN: 1536×384 и 384×1536, включая перестановку bias промежуточного слоя. '
          'На 8 входах проверено сохранение GELU-FFN. Порядок подбирается по всем координатам контрольной модели.']
 rows=[]
 for x in v['MiniLM_control']['candidates']:
  m=m32(x['down']);rows.append([x['name'],f"{m['mean_group_range_divided_by_row_std']:.4f}",
    f"{m['numeric_base_bpw']:.4f}",f"{m['code_base_bpw']:.4f}",f"{x['max_abs_ffn_error']:.2e}"])
 text.append(table(['Порядок','Нормированный диапазон','Численная база, бит/вес','Кодовая база, бит/вес','Ошибка FFN'],rows))
 text += ['На MiniLM кластеризация действительно уменьшает диапазон групп примерно на несколько процентов, '
          'но численная схема всё равно превышает 16 бит/вес. Огромный выигрыш идеальной глобальной сортировки '
          'не воспроизведён и здесь. Это важно: отрицательный результат не ограничен только Q4-повторами Llama.',
          '## Что проверено фактически',
          f"- {len(v['stream_roundtrips'])} сериализаций/декодирований: реальные строки до/после перестановки, "
          'отсортированный контроль, константные группы, положительный/отрицательный ноль и крайние конечные FP16. '
          'Размеры реально записанных байтов точно совпали с формулами; веса восстановились побитово.\n'
          '- Размеры полных матриц вычислены проходом по всем группам. Полный файл каждой матрицы '
          'не записывался; байтовый формат подтверждён описанными проверками.\n'
          f"- {len(full)} полных вариантов FFN Llama × 8 входов, все 4096 входных/выходных и 14336 скрытых каналов. "
          'FP64-выходы совпадают в допуске; обратная перестановка побитово восстанавливает все веса.\n'
          '- 6 вариантов FFN MiniLM × 8 входов, с перестановкой промежуточного bias.\n'
          '- Не проверялись токены полной перестроенной LLM, perplexity, интеграция в CUDA kernels и скорость инференса. '
          'Порядок суммирования в реальном FP16/FP32-движке может менять младшие биты; математическое тождество '
          'не является обещанием побитово одинакового вывода всей модели.',
          '## Связь с существующими работами',
          '[RPTQ, Yuan et al.](https://arxiv.org/abs/2304.01089) использует группировку каналов по диапазонам '
          'активаций и включает перестановки в соседние операции. Это подтверждает практическую полезность '
          'самого направления, но задача там — низкобитное квантование, а не наша точная запись весов через остатки. '
          'Приведённые здесь алгоритмы — собственные исследовательские реализации, не воспроизведение RPTQ.',
          '[Эксперимент по перестановкам весов в Hutter compression guide](https://bbondy.github.io/hutter/research/weight-permutations/) '
          'также использует согласованную перенумерацию нейронов. Автор сообщает небольшой выигрыш размера '
          'контейнера для сортировки по масштабу строк; это другая модель и другой кодек. '
          'Он не подтверждает возможность сжатия работающей LLM в сотни раз.',
          '## Вывод и границы поиска',
          'Реализованный поиск находит допустимые перестановки и иногда небольшое улучшение хранения. '
          'Однако у исследованных матриц похожесть одной части связей не означает похожесть всех связей нейрона. '
          'В результате общей перестановке не удаётся воспроизвести длинные однородные серии идеального примера.',
          'Это не доказательство невозможности другого алгоритма. Не исследованы все перестановки, '
          'совместная оптимизация каналов всей сети, другие lossless-кодеки или переобучение под структурированные веса. '
          'Нельзя переносить измеренные доли процента на все LLM. Предыдущие 209×/374× остаются результатами '
          'для отсортированного набора значений без информации о связях.',
          'Нативные тензоры исходного GGUF перечислены ниже; это гораздо компактнее их FP16-развёртки, '
          'и новый формат не продемонстрировал преимущество над этим рабочим представлением:']
 text.append(table(['Тензор','Тип GGUF','МиБ'],[[x['tensor'],x['type'],f"{x['bytes']/mib:.3f}"] for x in native]))
 text += ['## Воспроизведение',
          'Архив содержит исходный код, найденные перестановки NPZ, все таблицы JSON/CSV и этот отчёт. '
          'Веса модели не включены. Требуются локальные numpy, scipy, gguf, safetensors и исходные checkpoint. '
          'Пути заданы в скриптах и при переносе должны быть заменены. Скрипты не меняют исходные модели.',
          '```powershell\npython work/search_channel_groups.py\npython work/extend_channel_search.py\n'
          'python work/validate_channel_search.py\npython work/optimize_channel_bytes.py\npython work/report_channel_search.py\n```']
 reportpath=OUT/'channel_permutation_search_report_ru.md';reportpath.write_text('\n\n'.join(text)+'\n',encoding='utf-8')
 csvpath=OUT/'channel_permutation_search_results.csv'
 with csvpath.open('w',newline='',encoding='utf-8-sig') as f:
  writer=csv.writer(f);writer.writerow(['candidate','subset','block','numeric_base_bpw','code_base_bpw','dictionary_bpw','normalized_group_range'])
  for x in r['screening']:
   for subset in ['train','held_out','sorted_control_row','joint_train']:
    for m in x[subset]:writer.writerow([x['name'],subset,m['block'],m['numeric_base_bpw'],m['code_base_bpw'],m['dictionary_bpw'],m['mean_group_range_divided_by_row_std']])
 archive=OUT/'channel_permutation_search_experiment.zip'
 with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  for name in ['search_channel_groups.py','extend_channel_search.py','validate_channel_search.py','optimize_channel_bytes.py','report_channel_search.py','delta_codec.py','channel_group_permutations.npz']:
   z.write(ROOT/name,'work/'+name)
  for name in [reportpath.name,csvpath.name,'channel_group_search_results.json','channel_group_search_validation.json','channel_group_search_summary.json']:
   z.write(OUT/name,'outputs/'+name)
 with zipfile.ZipFile(archive) as z:assert z.testzip() is None
 print(json.dumps({'summary':summary,'report':str(reportpath),'archive':str(archive),'archive_bytes':archive.stat().st_size},indent=2))

if __name__=='__main__':run()
