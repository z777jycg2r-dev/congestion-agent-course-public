"""Conservative multilingual routes for unambiguous METR-LA questions.

Only complete, supported question patterns are accepted. The existing planner
handles other questions. All numbers come from existing deterministic tools.
"""
import re
import unicodedata
from datetime import date
from engine import hourly_speed

MONTHS = {m.lower(): i for i, m in enumerate(('January','February','March','April','May','June','July','August','September','October','November','December'), 1)}
MONTHS.update({k[:3]:v for k,v in list(MONTHS.items())})
_MONTH = '|'.join(sorted(MONTHS, key=len, reverse=True))
_DATE = re.compile(rf'(?<!\w)(?:\d{{4}}-\d{{1,2}}-\d{{1,2}}|\d{{1,2}}/\d{{1,2}}/\d{{4}}|(?:{_MONTH})\s+\d{{1,2}}(?:st|nd|rd|th)?[,]?\s+\d{{4}}|\d{{1,2}}\s+(?:{_MONTH})\s+\d{{4}}|\d{{4}}年\d{{1,2}}月\d{{1,2}}日)(?!\w)', re.I)


def language(question, default='zh'):
    q = question or ''
    if re.search(r'[\u3400-\u9fff]', q):
        return 'zh'
    if re.search(r'[ăâđêôơưĂÂĐÊÔƠƯ\u1ea0-\u1ef9]|\b(?:bao nhiêu|tốc độ|cảm biến|bản đồ|ngày|cho tôi|ùn tắc)\b', q, re.I):
        return 'vi'
    if re.search(r'\b(?:what|which|how|show|compare|give|tell|find|can|could|sensor|traffic|speed|accident|congestion|please|data)\b', q, re.I):
        return 'en'
    return default if default in ('en','vi','zh') else 'zh'


def normalize(q):
    q = unicodedata.normalize('NFD', q.lower().replace('đ','d').replace('Đ','D'))
    q = ''.join(c for c in q if unicodedata.category(c) != 'Mn')
    q = re.sub(r'\s+', ' ', q).strip().rstrip('?.!。？！').strip()
    return q


def _parse_date(raw, lang):
    s = raw.lower()
    nums = [int(x) for x in re.findall(r'\d+', s)]
    if re.match(r'\d{4}[-年]', s):
        y,m,d = nums
    elif '/' in s:
        a,b,y = nums
        if lang == 'vi' or a > 12:
            d,m = a,b
        elif b > 12:
            m,d = a,b
        elif a == b:
            m,d = a,b
        else:
            raise ValueError('ambiguous')
    else:
        month = re.search(_MONTH, s, re.I).group(0).lower()
        d,y = nums
        m = MONTHS[month]
    return date(y,m,d).isoformat()


def _say(lang, en, vi, zh):
    return {'en':en, 'vi':vi, 'zh':zh}[lang]


def _response(agent, tool, result, text, params=None, ran=True):
    params = params or {}
    result = dict(result)
    trace = dict(result.get('_trace') or {}, tool=tool, query_executed=ran,
                 data_source=agent.ds.source,
                 data_version=agent.ds.version, params=params)
    result['_trace'] = trace
    return {'tool':tool, 'answer':text, 'result':result, 'trace':trace,
            'params':params, 'route':{'tool':tool,'params':params},
            'via':'deterministic-direct', 'synth_via':'deterministic',
            'planner_status':'fallback', 'tool_status':'ok' if ran else 'not_run'}


def _guard(agent, lang, en, vi, zh):
    return _response(agent, 'capability', {'available':False}, _say(lang,en,vi,zh), ran=False)


def answer(agent, question, lang):
    if agent.ds.source != 'METR-LA':
        return None
    q = normalize(question)
    # Refuse requests for incident counts or explicit causal attribution, not
    # general conceptual questions. LA speed data cannot answer these requests.
    if (re.match(r'(?:how many|number of|what caused|were .* caused by|why (?:was|were|did|is)|co bao nhieu|bao nhieu|tai sao|nguyen nhan)', q)
            and re.search(r'\b(?:accidents?|crashes?|roadworks?|weather|congestion|slowdowns?|tai nan|thoi tiet|thi cong|un tac|tac duong)\b',q)
            and (re.search(r'\b(?:accidents?|crashes?|roadworks?|weather|tai nan|thoi tiet|thi cong)\b',q) or _DATE.search(q))) or re.search(r'(?:多少|几起).{0,8}(?:事故|车祸)|(?:事故|车祸).{0,8}(?:多少|几起)',q):
        # Only when no other region is explicitly requested.
        if re.search(r'chicago|芝加哥',q):
            return None
        return _guard(agent,lang,
            'METR-LA contains historical speed readings, not accident, roadwork or weather records. I cannot determine the requested event count or cause from these data.',
            'METR-LA chỉ có dữ liệu tốc độ lịch sử, không có hồ sơ tai nạn, thi công hoặc thời tiết. Không thể xác định số sự kiện hay nguyên nhân từ dữ liệu này.',
            'METR-LA 仅包含历史速度观测，不包含事故、施工或天气记录，无法据此确定事件数量或拥堵成因。')
    if lang not in ('en','vi'):
        return None
    matches = list(_DATE.finditer(q))
    template = _DATE.sub('@date@',q)
    # Exact question shapes: avoid silently ignoring added scope or constraints.
    suffix = r'(?: (?:on|for|during|ngay|vao ngay) @date@)?'
    source = r'(?: (?:in|across|from) (?:the )?(?:metr-la(?: dataset)?|dataset|all sensors)| (?:trong|cua) (?:bo du lieu )?(?:metr-la|du lieu))?'
    prefix = r'(?:(?:please |can you |could you |tell me |show me |cho toi biet |hay )*)'
    patterns = [
        ('count',r'(?:how many (?:traffic )?sensors (?:are (?:included|there)|does (?:the )?(?:metr-la|dataset) (?:have|contain))|how many (?:traffic )?sensors|what is the (?:total )?number of sensors|(?:bo du lieu )?(?:metr-la )?co bao nhieu cam bien|bao nhieu cam bien|tong so cam bien)'+source),
        ('speed',r'(?:what (?:is|was) (?:the )?|calculate (?:the )?|average |)?(?:average (?:observed |traffic )?speed|mean (?:observed |traffic )?speed|toc do trung binh)(?: (?:la bao nhieu|bao nhieu))?'+source+suffix+r'(?: (?:la bao nhieu|bao nhieu))?'),
        ('valid',r'(?:how many valid (?:observations|readings)|what (?:is|was) (?:the )?(?:total )?number of valid (?:observations|readings)|(?:co )?bao nhieu (?:quan trac|mau|ban ghi) hop le|so quan trac hop le)'+source+suffix),
        ('availability',r'(?:(?:what (?:is|was) (?:the )?)?(?:data availability|data completeness)|ty le du lieu hop le|do day du du lieu)'+source+suffix+r'(?: (?:la bao nhieu|bao nhieu))?'),
        ('lowest',r'(?:which (?:traffic )?sensor (?:recorded|had|has) the lowest (?:daily )?(?:average|mean) (?:observed )?speed|which sensor was the slowest|cam bien nao co toc do trung binh thap nhat)'+source+suffix),
        ('hourly',r'(?:which sensor and (?:hour|time(?: of day)?) (?:recorded|had) the lowest (?:hourly )?(?:average|mean) (?:observed )?speed|which sensor recorded the lowest hourly average speed(?: and (?:at )?what (?:hour|time))?|cam bien nao va khung gio nao co toc do trung binh theo gio thap nhat)'+source+r' (?:on|for|ngay|vao ngay) @date@(?: and show (?:it|that sensor) on the map| va hien thi tren ban do)?'),
        ('morning_peak', r'(?:when is traffic worst in the morning|what time (?:is traffic worst|is congestion highest) in the morning|thoi diem nao buoi sang tac duong nhat|buoi sang tac duong nhat luc may gio)'),
        ('weekly',r'(?:(?:which (?:road|sensor) deteriorated (?:the )?most this week)|compare traffic conditions between (?:the )?two weeks|compare (?:w0 (?:and|with|vs\.?) w1|w1 (?:and|with|vs\.?) w0)|which sensor (?:experienced|showed|had) the (?:largest|greatest) (?:deterioration|increase in congestion index) (?:between (?:the )?two weeks|from w0 to w1)|so sanh tinh trang giao thong giua hai tuan|cam bien nao co muc tang chi so un tac lon nhat tu w0 den w1)'),
    ]
    metric = next((m for m,p in patterns if re.fullmatch(prefix+p,template)),None)
    if not metric:
        return None
    day = None
    if matches:
        try:
            if len(matches)!=1: return None
            day = _parse_date(matches[0].group(),lang)
        except ValueError:
            return _guard(agent,lang,'Please use an unambiguous valid date in YYYY-MM-DD format.','Hãy nhập ngày hợp lệ theo định dạng YYYY-MM-DD.','请输入有效的 YYYY-MM-DD 日期。')
    if metric == 'hourly':
        r = hourly_speed.slowest(agent.ds,day)
        r['show_map'] = ('show' in q or 'ban do' in q)
        description = hourly_speed.describe(r,lang)
        if r.get('available'):
            description += _say(lang, ' Speed unit assumed, not verified.', ' Đơn vị tốc độ là giả định, chưa xác minh.', '')
        out = _response(agent,'daily_slowest_sensor',r,description,{'date':day},ran=bool(r.get('available')))
    elif metric == 'morning_peak':
        params = {'hour_range': (6, 12)}
        result = agent.execute('analyze_time_slots', params)
        peaks = [(index, hour, sensor) for sensor, profile in result['per_road'].items()
                 for hour, index in profile['peak_hours']]
        if not peaks:
            return _guard(agent, lang, 'No historical readings are available for 06:00–12:00.',
                          'Không có quan trắc lịch sử trong khung 06:00–12:00.', '')
        index, hour, sensor = min(peaks, key=lambda row: (-row[0], row[1], row[2]))
        text = _say(lang,
            f'The highest sensor-hour mean in the historical sample between 06:00 and noon was {index:.2f} at {hour:02d}:00 ({sensor}). This is a sensor-level peak on the dataset clock (local timezone unverified), not a network-wide average or live traffic.',
            f'Trong mẫu lịch sử từ 06:00 đến 12:00, chỉ số trung bình theo giờ cao nhất tại một cảm biến là {index:.2f}, lúc {hour:02d}:00 ({sensor}). Đây là đỉnh ở cấp cảm biến theo giờ của bộ dữ liệu (chưa xác minh múi giờ địa phương), không phải trung bình toàn mạng hay giao thông thời gian thực.', '')
        out = _response(agent, 'analyze_time_slots', result, text, params)
    elif metric == 'weekly':
        r = agent.execute('compare_periods',{})
        rk = r.get('ranking') or []
        ab = r.get('absolute_top') or []
        if not rk or not ab: return None
        first, absolute = rk[0],ab[0]
        sid = str(first['road_id']).removeprefix('METR-')
        aid = str(absolute['road_id']).removeprefix('METR-')
        wins = r['windows']; w0=' – '.join(str(t)[:10] for t in wins['W0']); w1=' – '.join(str(t)[:10] for t in wins['W1'])
        n = len(rk); worse = sum(x['delta_c']>0 for x in rk); better = sum(x['delta_c']<0 for x in rk)
        text = _say(lang,
            f'Among {n} eligible sampled sensors, {worse} worsened and {better} improved. Sensor {sid} had the largest increase (+{first["delta_c"]:.4f} index points); sensor {aid} had the highest W1 mean index ({absolute["mean_c_w1"]:.3f}). W0: {w0}; W1: {w1}. This is a speed-based proxy for the sampled sensors, not the entire network.',
            f'Trong {n} cảm biến mẫu đủ điều kiện, {worse} xấu đi và {better} cải thiện. Cảm biến {sid} có mức tăng lớn nhất (+{first["delta_c"]:.4f} điểm); cảm biến {aid} có chỉ số trung bình W1 cao nhất ({absolute["mean_c_w1"]:.3f}). W0: {w0}; W1: {w1}. Đây là chỉ số dựa trên tốc độ của mẫu, không đại diện toàn mạng.', '')
        if 'this week' in q:
            text = (f'Sensor {sid} had the largest change in the congestion index among the sampled sensors: '
                    f'{first["delta_c"]:+.4f} index points. This compares historical W0 ({w0}) '
                    f'with W1 ({w1}); live weekly readings are unavailable.')
        out = _response(agent,'compare_periods',r,text)
    else:
        p={'metric':'top_lowest' if metric=='lowest' else 'overview','date':day,'top_n':1 if metric=='lowest' else 10}
        r=agent.execute('dashboard_stats',p)
        if r.get('error'):
            if r.get('kind')=='dashboard_date_out_of_range':
                a,b=r['available_from'],r['available_to']
                return _guard(agent,lang,f'Available dates: {a} to {b}. The requested date {day} is outside that range.',f'Dữ liệu có từ {a} đến {b}. Ngày {day} nằm ngoài phạm vi.','日期超出范围。')
            return _guard(agent,lang,'Dashboard data are unavailable. Check the data files.','Không có dữ liệu dashboard. Hãy kiểm tra các tệp dữ liệu.','看板数据不可用。')
        k=r['kpi']; n=k['total_sensors']; a,b=r['date_from'],r['date_to']; scope=a if a==b else f'{a} – {b}'
        v=k['average_observed_speed']; count=k['total_valid_observations']; expected=k['expected_slots']; cov=k['data_completeness']
        if metric=='count':
            text=_say(lang,f'METR-LA contains {n} registered traffic sensors in Los Angeles.',f'METR-LA có {n} cảm biến giao thông đăng ký tại Los Angeles.','')
        elif metric=='speed' and v is not None:
            text=_say(lang,f'The average observed speed was {v:.2f} (mph assumed; unit unverified).',f'Tốc độ quan sát trung bình là {v:.2f} (giả định mph, chưa xác minh đơn vị).','')
        elif metric=='valid':
            text=_say(lang,f'{count:,} of {expected:,} expected observations were valid.',f'Có {count:,} quan trắc hợp lệ trên {expected:,} ô dữ liệu dự kiến.','')
        elif metric=='availability' and cov is not None:
            text=_say(lang,f'Published-data availability was {cov:.2%} ({count:,}/{expected:,} slots).',f'Tỷ lệ dữ liệu công bố hợp lệ là {cov:.2%} ({count:,}/{expected:,} ô).','')
        elif metric=='lowest' and r.get('top10'):
            x=r['top10'][0]; text=_say(lang,f'Sensor {x["sensor_id"]} had the lowest eligible mean speed: {x["mean"]:.2f} (mph assumed; unit unverified). Valid readings: {x["n_valid"]:,}; coverage {x["coverage"]:.2%}. Ranking requires at least 25% coverage.',f'Cảm biến {x["sensor_id"]} có tốc độ trung bình thấp nhất trong nhóm đủ điều kiện: {x["mean"]:.2f} (giả định mph). Số mẫu hợp lệ: {x["n_valid"]:,}; độ phủ {x["coverage"]:.2%}. Ngưỡng xếp hạng là 25%.','')
        else:
            text=_say(lang,'No eligible valid observations for this selection.','Không có quan trắc hợp lệ đủ điều kiện trong phạm vi này.','')
        text += _say(lang,f' Scope: {scope}; full registry of {n} sensors. Historical data, not live traffic.',f' Phạm vi: {scope}; toàn bộ danh mục {n} cảm biến. Dữ liệu lịch sử, không phải thời gian thực.','')
        out=_response(agent,'dashboard_stats',r,text,p)
    if out['trace']['query_executed']:
        agent._fire_exec(out['result'],out['tool'],question)
        agent._remember_focus(out['tool'],out['result'])
    if out['tool'] in ('compare_periods','dashboard_stats'):
        out['result'] = agent._trim(out['tool'],out['result'])
    return out


def is_map_followup(question):
    q=normalize(question)
    return bool(re.fullmatch(r'(?:please )?(?:show|display|locate|open) (?:me )?(?:this|that|the same|the previous) (?:sensor|result|location)(?: on the map)?|(?:please )?show (?:me )?it on the map|(?:hay )?(?:hien thi|mo|dinh vi|cho toi xem) (?:cam bien nay|cam bien do|ket qua nay|ket qua truoc)(?: tren ban do)?',q))
