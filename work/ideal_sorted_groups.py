"""Ideal globally sorted FP16 groups: exact numeric base + scaled residual.

No coordinate permutation is included. Results describe a sorted multiset,
not a function-preserving transformed neural network.
"""
from collections import deque
from pathlib import Path
import csv,json,math,struct,time,zipfile
import numpy as np
from delta_codec import ordered_keys,from_keys

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs'
MIB=2**20

def units(raw):
    # Every finite FP16 number is exactly an integer multiple of 2^-24.
    return np.rint(raw.view(np.float16).astype(np.float64)*2**24).astype(np.int64)

def numeric_reconstruct(base,q,shift,preserve_base_zero_sign=False):
    literal=shift==255
    safe_shift=np.where(literal,0,shift).astype(np.int64)
    safe_q=np.where(literal,0,q).astype(np.int64)
    result=((units(base)+(safe_q<<safe_shift)).astype(np.float64)/2**24).astype(np.float16).view(np.uint16)
    # Preserve the sign of a zero base when the residual is zero.
    result[q==0]=base[q==0]
    if preserve_base_zero_sign:result[((result&32767)==0)&((base&32768)!=0)]=32768
    result[literal]=q[literal].astype(np.uint16)
    return result

def fixed_groups(sorted_raw,block):
    n=sorted_raw.size
    assert n%block==0 and np.isfinite(sorted_raw.view(np.float16)).all()
    values=units(sorted_raw).reshape(-1,block)
    dif=(values-values[:,0:1]).astype(np.uint64)
    combined=np.bitwise_or.reduce(dif,axis=1)
    low=combined & (~combined+np.uint64(1))
    shift=np.zeros(combined.size,np.uint8)
    nz=combined!=0
    shift[nz]=np.log2(low[nz].astype(np.float64)).astype(np.uint8)
    maxq=dif[:,-1]>>shift.astype(np.uint64)
    bits=np.zeros(maxq.size,np.uint8)
    bits[nz]=np.floor(np.log2(maxq[nz].astype(np.float64))).astype(np.uint8)+1
    # A numeric residual cannot distinguish +/- zero inside a mixed group.
    # Rare groups containing -0 use an explicit raw16 escape (shift=255).
    literal=np.any(sorted_raw.reshape(-1,block)==0x8000,axis=1)
    shift[literal]=255;bits[literal]=16
    starts=np.arange(0,n,block,dtype=np.int64)
    lengths=np.full(starts.size,block,np.uint32)
    residual_bits=int(np.sum(bits.astype(np.int64)*lengths))
    # Header: magic, n, block size, group count; base16 + shift8 + bits8.
    size=20+starts.size*4+(residual_bits+7)//8+8
    stats={'kind':'fixed_numeric','block':block,'groups':starts.size,'bytes':size,
           'header_bytes':20+starts.size*4,'residual_bits':residual_bits,'guard_bytes':8,
           'bpw':size*8/n,'compression_ratio':n*2/size,
           'zero_residual_group_fraction':float(np.mean(bits==0)),
           'raw16_escape_groups':int(literal.sum()),
           'width_histogram':{str(int(b)):int(c) for b,c in zip(*np.unique(bits,return_counts=True))}}
    return {'base':sorted_raw[starts],'lengths':lengths,'shift':shift,'bits':bits,'stats':stats}

def optimal_segments(keys,counts):
    """Exact DP over distinct-run boundaries, within one sign/exponent.

    Each group costs 56 metadata bits + n * width residual bits. Residuals
    share a bitstream, so byte padding is only charged once at the end.
    Sliding minima reduce the recurrence to O(11 * distinct_values).
    """
    u=len(keys);prefix=np.r_[np.int64(0),np.cumsum(counts,dtype=np.int64)]
    dp=np.zeros(u+1,np.int64);back=np.zeros(u+1,np.int32);width=np.zeros(u+1,np.uint8)
    segment=from_keys(keys)>>10
    queues=[deque() for _ in range(11)]
    segment_start=0
    for end in range(1,u+1):
        j=end-1
        if j and segment[j]!=segment[j-1]:segment_start=j
        best=10**30;best_j=0;best_b=0
        for b,q in enumerate(queues):
            score=int(dp[j])-b*int(prefix[j])
            while q and q[-1][1]>=score:q.pop()
            q.append((j,score))
            minimum_key=int(keys[j])-((1<<b)-1)
            while q[0][0]<segment_start or int(keys[q[0][0]])<minimum_key:q.popleft()
            cost=q[0][1]+56+b*int(prefix[end])
            if cost<best:best,best_j,best_b=cost,q[0][0],b
        dp[end]=best;back[end]=best_j;width[end]=best_b
    groups=[];end=u
    while end:
        start=int(back[end]);groups.append((start,end,int(width[end])));end=start
    groups.reverse()
    starts=np.array([prefix[s] for s,e,b in groups],np.int64)
    lengths=np.array([prefix[e]-prefix[s] for s,e,b in groups],np.uint32)
    base=from_keys(np.array([keys[s] for s,e,b in groups],np.uint16))
    bits=np.array([b for s,e,b in groups],np.uint8)
    exponent=(base>>10)&31
    shift=(np.maximum(exponent,1)-1).astype(np.uint8)
    residual_bits=int(np.sum(lengths.astype(np.int64)*bits))
    size=16+len(groups)*7+(residual_bits+7)//8+8
    assert int(dp[u])==len(groups)*56+residual_bits
    stats={'kind':'adaptive_numeric','groups':len(groups),'bytes':size,'bpw':size*8/int(prefix[-1]),
           'compression_ratio':int(prefix[-1])*2/size,'header_bytes':16+len(groups)*7,
           'residual_bits':residual_bits,'guard_bytes':8,'zero_residual_groups':int(np.sum(bits==0)),
           'zero_residual_weight_fraction':float(lengths[bits==0].sum()/prefix[-1]),
           'dp_optimal_bits_excluding_global_header_and_guard':int(dp[u]),
           'optimality_scope':'All distinct-run boundaries within each FP16 sign/exponent segment; fixed 7-byte group metadata; shared residual bitstream.'}
    return {'base':base,'lengths':lengths,'shift':shift,'bits':bits,'stats':stats}

def verify_dp():
    rng=np.random.default_rng(20261227)
    for trial in range(80):
        # Include sign/exponent boundaries, duplicates and nonuniform counts.
        keys=np.unique(rng.integers(31800,33900,size=rng.integers(2,23),dtype=np.uint16))
        counts=rng.integers(1,100,size=len(keys),dtype=np.int64)
        obj=optimal_segments(keys,counts);prefix=np.r_[0,np.cumsum(counts)]
        segments=from_keys(keys)>>10
        dp=[0]
        for end in range(1,len(keys)+1):
            options=[]
            for start in range(end):
                if segments[start]!=segments[end-1]:continue
                b=int(int(keys[end-1])-int(keys[start])).bit_length()
                options.append(dp[start]+56+b*int(prefix[end]-prefix[start]))
            dp.append(min(options))
        assert dp[-1]==obj['stats']['dp_optimal_bits_excluding_global_header_and_guard']
    return {'tiny_exhaustive_dp_comparisons':80,'passed':True}

def serialize(sorted_raw,obj):
    n=sorted_raw.size;g=obj['base'].size
    fixed=obj['stats']['kind']=='fixed_numeric'
    if fixed:
        dtype=np.dtype([('base','<u2'),('shift','u1'),('bits','u1')])
        meta=np.empty(g,dtype);meta['base']=obj['base'];meta['shift']=obj['shift'];meta['bits']=obj['bits']
        head=struct.pack('<4sQII',b'FGN1',n,obj['stats']['block'],g)
    else:
        dtype=np.dtype([('base','<u2'),('length','<u4'),('bits','u1')])
        meta=np.empty(g,dtype);meta['base']=obj['base'];meta['length']=obj['lengths'];meta['bits']=obj['bits']
        head=struct.pack('<4sQI',b'AGN1',n,g)
    starts=np.r_[0,np.cumsum(obj['lengths'],dtype=np.int64)]
    offsets=np.r_[0,np.cumsum(obj['lengths'].astype(np.int64)*obj['bits'])]
    stream=np.zeros((int(offsets[-1])+7)//8+8,np.uint8)
    base_units=units(obj['base'])
    for start in range(0,n,131072):
        index=np.arange(start,min(start+131072,n),dtype=np.int64)
        group=np.searchsorted(starts[1:],index,side='right')
        literal=obj['shift'][group]==255
        safe_shift=np.where(literal,0,obj['shift'][group])
        q=((units(sorted_raw[index])-base_units[group])>>safe_shift).astype(np.uint64)
        q[literal]=sorted_raw[index][literal]
        assert np.all(q<(np.uint64(1)<<obj['bits'][group].astype(np.uint64)))
        assert np.array_equal(numeric_reconstruct(obj['base'][group],q,obj['shift'][group],not fixed),sorted_raw[index])
        pos=offsets[group]+(index-starts[group])*obj['bits'][group]
        active=obj['bits'][group]!=0
        q=q[active];pos=pos[active]
        byte=pos>>3;shift=(pos&7).astype(np.uint64);word=q<<shift
        for j in range(7):np.bitwise_or.at(stream,byte+j,((word>>(j*8))&255).astype(np.uint8))
    data=head+meta.tobytes()+stream.tobytes()
    assert len(data)==obj['stats']['bytes']
    return data

def decode(data):
    fixed=data[:4]==b'FGN1'
    if fixed:
        _,n,block,g=struct.unpack_from('<4sQII',data)
        dtype=np.dtype([('base','<u2'),('shift','u1'),('bits','u1')]);headlen=20
    else:
        assert data[:4]==b'AGN1'
        _,n,g=struct.unpack_from('<4sQI',data)
        dtype=np.dtype([('base','<u2'),('length','<u4'),('bits','u1')]);headlen=16
    meta=np.frombuffer(data,dtype,count=g,offset=headlen)
    lengths=np.full(g,block,np.uint32) if fixed else meta['length']
    shift=meta['shift'] if fixed else (np.maximum((meta['base']>>10)&31,1)-1).astype(np.uint8)
    starts=np.r_[0,np.cumsum(lengths,dtype=np.int64)]
    offsets=np.r_[0,np.cumsum(lengths.astype(np.int64)*meta['bits'])]
    assert int(starts[-1])==n
    stream=np.frombuffer(data,np.uint8,offset=headlen+g*dtype.itemsize)
    result=np.empty(n,np.uint16)
    for start in range(0,n,131072):
        index=np.arange(start,min(start+131072,n),dtype=np.int64)
        group=np.searchsorted(starts[1:],index,side='right')
        pos=offsets[group]+(index-starts[group])*meta['bits'][group]
        byte=pos>>3;word=np.zeros(index.size,np.uint64)
        for j in range(7):word|=stream[byte+j].astype(np.uint64)<<(8*j)
        q=(word>>(pos&7).astype(np.uint64))&((np.uint64(1)<<meta['bits'][group].astype(np.uint64))-1)
        result[index]=numeric_reconstruct(meta['base'][group],q,shift[group],not fixed)
    return result

def rle_encode(sorted_raw):
    starts=np.r_[0,np.flatnonzero(sorted_raw[1:]!=sorted_raw[:-1])+1]
    counts=np.diff(np.r_[starts,sorted_raw.size])
    data=bytearray(struct.pack('<4sQI',b'RLE1',sorted_raw.size,starts.size))
    for raw,count in zip(sorted_raw[starts],counts):
        data.extend(struct.pack('<H',int(raw)));count=int(count)
        while count>=128:data.append((count&127)|128);count>>=7
        data.append(count)
    return bytes(data)

def rle_decode(data):
    magic,n,g=struct.unpack_from('<4sQI',data);assert magic==b'RLE1'
    values=np.empty(g,np.uint16);counts=np.empty(g,np.int64);p=16
    for i in range(g):
        values[i]=struct.unpack_from('<H',data,p)[0];p+=2
        count=0;shift=0
        while True:
            b=data[p];p+=1;count|=(b&127)<<shift
            if b<128:break
            shift+=7
        counts[i]=count
    assert p==len(data) and counts.sum()==n
    return np.repeat(values,counts)

def verify_codec_edges():
    values=np.array([0,32768,1,32769,1023,33791,1024,33792,15360,48128,31743,64511,0,32768,1,32769],np.uint16)
    sorted_raw=from_keys(np.sort(ordered_keys(values)))
    unique,counts=np.unique(ordered_keys(sorted_raw),return_counts=True)
    for obj in [fixed_groups(sorted_raw,b) for b in (4,8,16)]+[optimal_segments(unique,counts)]:
        assert np.array_equal(decode(serialize(sorted_raw,obj)),sorted_raw)
    assert np.array_equal(rle_decode(rle_encode(sorted_raw)),sorted_raw)
    return {'signed_zero_subnormal_max_finite_roundtrips':5,'passed':True}

def profile(raw,name,native_bytes=None):
    start=time.perf_counter();keys=np.sort(ordered_keys(raw));sorted_raw=from_keys(keys)
    unique,counts=np.unique(keys,return_counts=True)
    print('DATASET',name,'n',raw.size,'unique',len(unique),flush=True)
    fixed=[];best_obj=None
    for block in (16,32,64,128,256,512,1024,2048,4096,8192,16384,65536):
        if raw.size%block:continue
        obj=fixed_groups(sorted_raw,block);fixed.append(obj['stats'])
        if best_obj is None or obj['stats']['bytes']<best_obj['stats']['bytes']:best_obj=obj
    adaptive=optimal_segments(unique,counts)
    validation=[]
    for obj in (best_obj,adaptive):
        packed=serialize(sorted_raw,obj);restored=decode(packed)
        assert np.array_equal(restored,sorted_raw)
        obj['stats']['serialized_roundtrip_bit_exact']=True
        validation.append({'kind':obj['stats']['kind'],'bytes':len(packed),'bit_exact':True})
        print('ENCODING',name,obj['stats'],flush=True)
    packed=rle_encode(sorted_raw);restored=rle_decode(packed)
    assert np.array_equal(restored,sorted_raw)
    rle={'kind':'constant_runs','groups':len(unique),'bytes':len(packed),'bpw':len(packed)*8/raw.size,
         'compression_ratio':raw.size*2/len(packed),'serialized_roundtrip_bit_exact':True,
         'format':'FP16 constant + ULEB128 repetition count, 16-byte global header, no per-weight residuals.'}
    result={'name':name,'n':raw.size,'original_fp16_bytes':raw.nbytes,'native_storage_bytes':native_bytes,
            'unique_fp16_values':len(unique),'median_repetitions':float(np.median(counts)),
            'fixed':fixed,'best_fixed':best_obj['stats'],'adaptive':adaptive['stats'],'rle':rle,
            'validation':validation,'wall_seconds_including_sort_and_cpu_validation':time.perf_counter()-start,
            'permutation_map_bytes_accounted':0,
            'plain_inverse_permutation_bits_per_weight':int(raw.size-1).bit_length(),
            'plain_inverse_permutation_bytes':(raw.size*int(raw.size-1).bit_length()+7)//8}
    print('RLE',name,rle,flush=True)
    return result

def local_sort_controls(raw):
    result=[]
    for size in (32,128,1024,4096,65536):
        sorted_raw=from_keys(np.sort(ordered_keys(raw).reshape(-1,size),axis=1)).ravel()
        # One base per sorted tile and one common width per tile.
        obj=fixed_groups(sorted_raw,size)
        stats=obj['stats'];stats['sort_scope_weights']=size
        result.append(stats)
    return result

def markdown_table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])

def make_report(report):
    main=report['datasets'][0]
    rows=[]
    for r in main['fixed']:
        rows.append([r['block'],r['groups'],f"{r['bytes']/MIB:.4f}",f"{r['bpw']:.4f}",f"{r['compression_ratio']:.2f}×"])
    texts=['# Идеально отсортированные веса: константы групп и остатки',
           '27 декабря 2026. Эксперимент на локальных весах. Считается размер сериализованного представления; скорость инференса не измеряется.',
           '## Условие идеального случая',
           'Веса полностью сортируются по численному значению. Стоимость карты исходного порядка намеренно равна нулю, '
           'как задано в эксперименте. Алгоритм восстанавливает отсортированный массив побитово. '
           'Это сохранение набора весов, но не исходной матрицы с её связями. Работоспособная LLM из этого эксперимента не получена.',
           '## Формат',
           'Каждая группа представлена как **wᵢ = A + 2ˢ qᵢ**, где A — FP16-константа, qᵢ — неотрицательный целый остаток. '
           'Общий шаг выбран так, чтобы восстановление было точным, без квантования или округления весов. '
           'Малый остаток упаковывается в нужное число битов. Здесь используются настоящие численные разности с базой, '
           'а не только разности кодов FP16.',
           '- Фиксированные группы: 2 байта базы, 1 байт показателя шага, 1 байт ширины остатка на группу; '
           '20 байт общего заголовка и 8 защитных байт потока. Шаг — наибольшая степень двойки, делящая все разности в группе, '
           'в единицах 2⁻²⁴. Длины групп заданы общим размером B. Редкие группы с отрицательным нулём '
           'помечаются показателем 255 и сохраняют исходные 16-битные значения, чтобы различать +0 и −0.\n'
           '- Адаптивные группы: 2 байта базы, 4 байта длины, 1 байт ширины; 16 байт общего заголовка и 8 защитных байт. '
           'Группа не пересекает границу знака/экспоненты FP16, поэтому точный шаг выводится из базы. '
           'Динамическое программирование выбирает оптимальные границы среди границ серий одинаковых значений '
           'для этого конкретного формата. Это не доказательство глобального оптимума среди всех кодеков.\n'
           '- Чистые константы: одна FP16-константа на каждую серию одинаковых весов и число повторов ULEB128. '
           'Остатки нулевые и не хранятся; общий заголовок занимает 16 байт.\n'
           '- Общий поток остатков упакован без выравнивания каждой группы на байт. Все заголовки, базы, длины, '
           'ширины, масштабы и защитные байты включены в размеры. Отдельного индекса для быстрого случайного доступа нет; '
           'для него понадобятся дополнительные данные либо поиск по префиксам длин.',
           '## Основная матрица Llama',
           f"`blk.15.attn_q.weight`, 4096×4096: {main['n']:,} весов, {main['original_fp16_bytes']/MIB:.0f} МиБ FP16. "
           f"Различных FP16-значений: **{main['unique_fp16_values']:,}**, медианное число повторов одного значения: {main['median_repetitions']:.0f}. "
           'Матрица восстановлена из локального Q4_K GGUF и округлена до FP16. Это особенно благоприятный для повторов источник.',
           markdown_table(['Весов/фиксированная группа','Групп','Размер, МиБ','Бит/вес','Сжатие к FP16'],rows)]
    rows=[]
    for key,label in [('best_fixed','Лучшая фиксированная группа'),('adaptive','Адаптивная база + остатки'),('rle','Константа + число повторов')]:
        r=main[key];rows.append([label,r['groups'],f"{r['bytes']/1024:.2f}",f"{r['bytes']/MIB:.5f}",f"{r['compression_ratio']:.1f}×"])
    texts.append(markdown_table(['Вариант','Групп','КиБ','МиБ','Сжатие к FP16'],rows))
    texts += [f"В адаптивном варианте {100*main['adaptive']['zero_residual_weight_fraction']:.2f}% весов находятся в группах "
              'с нулевыми остатками. При свободной глобальной сортировке длинные серии одинаковых FP16-значений становятся '
              'главным источником сжатия. Последний вариант — предельный случай предложенной схемы групповых констант.',
              'Нативный Q4_K-тензор занимает 9 МиБ. Отношение к 32 МиБ FP16 выше не является улучшением нативного '
              'формата работающей модели: у отсортированного потока отсутствует информация о связях. '
              'Восстановление оригинального checkpoint до квантования не выполняется.',
              '## Контроль на других данных']
    rows=[]
    for d in report['datasets']:
        rows.append([d['name'],f"{d['original_fp16_bytes']/MIB:.3f}",d['unique_fp16_values'],
                     f"{d['best_fixed']['compression_ratio']:.1f}×",f"{d['adaptive']['compression_ratio']:.1f}×",f"{d['rle']['compression_ratio']:.1f}×"])
    texts.append(markdown_table(['Данные','FP16, МиБ','Различных значений','Фиксированные группы','Адаптивные группы','Серии констант'],rows))
    texts += ['MiniLM взят из локального неквантованного FP32 safetensors, затем округлён до FP16. '
              'Побитовая точность относится к этому FP16-входу, не к исходному FP32. Gaussian — синтетический контроль, не обученная модель. '
              'Даже без исходного Q4 повторы возникают из-за конечного множества FP16-значений. '
              'Нельзя переносить коэффициенты на FP32 или на произвольные размеры матриц.',
              '## Если сортировка ограничена небольшими участками',
              'Дополнительная проверка: сортируем только внутри каждого участка и даём ему одну базу. '
              'Карта исходного порядка также не учитывается. Это не оптимальный многогрупповой кодек для участка, '
              'а контроль влияния области сортировки.']
    texts.append(markdown_table(['Размер участка/группы','Размер, МиБ','Бит/вес','Сжатие'],[
        [r['sort_scope_weights'],f"{r['bytes']/MIB:.3f}",f"{r['bpw']:.3f}",f"{r['compression_ratio']:.2f}×"]
        for r in report['local_sort_controls']]))
    texts += ['## Проверки и ограничения',
              '- Для лучшего фиксированного, адаптивного и формата серий на каждой из трёх выборок реально созданы байты, '
              'затем выполнены декодирование и побитовое сравнение всего отсортированного массива.\n'
              '- Динамическое программирование сопоставлено с полным перебором границ на 80 малых случайных задачах.\n'
              '- Все проверенные массивы конечны. Дополнительно проверены +0, −0, субнормальные и максимальные конечные FP16. '
              'Это экспериментальный код, не универсальная библиотека обработки NaN/Inf.\n'
              '- Конкретные коэффициенты зависят от числа весов, их распределения и числа повторов. '
              'Память GPU, скорость поиска группы и матричного умножения не измерены.\n'
              '- Не выполнена согласованная перестановка нейронов, сохраняющая функцию модели. '
              'Не хранится и не восстанавливается оригинальная перестановка.',
              f"Для масштаба: простая карта из {main['plain_inverse_permutation_bits_per_weight']}-битных исходных индексов "
              f"для этой матрицы занимала бы **{main['plain_inverse_permutation_bytes']/MIB:.0f} МиБ**. "
              'Это размер прямой таблицы, не нижняя граница и не оценка лучшего сжатого описания порядка. '
              'Именно отсутствие информации о порядке объясняет возможность столь большого идеального выигрыша.',
              '## Воспроизведение',
              'Архив содержит скрипт, вспомогательный модуль и JSON/CSV с результатами. Модель и массив весов не включены. '
              'Требуются numpy и safetensors; для извлечения матрицы из GGUF — gguf. '
              'На текущем компьютере исходная матрица находится в `work/llama_q_fp16_bits.npy`. '
              'При переносе нужно сначала выполнить `work/analyze_weights.py`, указав локальный путь к модели.',
              '```powershell\npython work/ideal_sorted_groups.py\n```']
    path=OUT/'ideal_sorted_groups_report_ru.md';path.write_text('\n\n'.join(texts)+'\n',encoding='utf-8')
    csvpath=OUT/'ideal_sorted_groups_results.csv'
    with csvpath.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['dataset','kind','block','groups','bytes','bpw','compression_ratio'])
        for d in report['datasets']:
            for r in d['fixed']+[d['adaptive'],d['rle']]:
                writer.writerow([d['name'],r['kind'],r.get('block',''),r['groups'],r['bytes'],r['bpw'],r['compression_ratio']])
    archive=OUT/'ideal_sorted_groups_experiment.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in ['ideal_sorted_groups.py','delta_codec.py','analyze_weights.py']:z.write(ROOT/name,'work/'+name)
        for name in [path.name,csvpath.name,'ideal_sorted_groups_results.json']:z.write(OUT/name,'outputs/'+name)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print('DELIVERABLES',str(path),str(archive),flush=True)

def run():
    report={'date':'2026-12-27','assumption':'Globally sorted weights; original order and permutation-map costs excluded.',
            'dp_validation':verify_dp(),'edge_validation':verify_codec_edges(),'datasets':[]}
    real=np.load(ROOT/'llama_q_fp16_bits.npy')
    report['datasets'].append(profile(real,'Llama Q4_K-derived FP16, full attention matrix',native_bytes=9*MIB))
    report['local_sort_controls']=local_sort_controls(real)
    del real
    import safetensors.numpy
    mini=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/blobs/53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'
    tensors=safetensors.numpy.load_file(str(mini))
    selected=[(k,v) for k,v in tensors.items() if v.ndim==2 and 'encoder.layer.0.' in k and v.size>=100000]
    control=np.concatenate([v.ravel() for k,v in selected]).astype(np.float16).view(np.uint16)
    report['datasets'].append(profile(control,'MiniLM original FP32 checkpoint rounded to FP16'))
    synthetic=np.random.default_rng(20261227).normal(0,.02,1048576).astype(np.float16).view(np.uint16)
    report['datasets'].append(profile(synthetic,'Synthetic Gaussian FP16 control'))
    report['source_note']='All losslessness checks refer to the FP16 inputs. GGUF dequantization/FP32 rounding is preprocessing.'
    report['MiniLM_tensor_names']=[k for k,v in selected]
    (OUT/'ideal_sorted_groups_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    make_report(report)

if __name__=='__main__':run()
