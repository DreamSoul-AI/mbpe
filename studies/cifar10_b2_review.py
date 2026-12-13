"""Offline companion to the measured ledgers. No network or external assets."""
from html import escape
from cifar10_b2_select import table, read, sha, ARMS


NAMES={'raw':'原字节', 'freq':'同池频次', 'em':'同池 Unigram', 'cost':'按 B2 选词',
       'rank':'原频次表', 'uni':'原 Unigram 表'}
LABEL={'fit':'拟合 80 图','dev':'已见开发 20 图'}


def grid(header,body):
    def tr(row,tag):
        return '<tr>'+''.join(f'<{tag}>{x}</{tag}>' for x in row)+'</tr>'
    return '<div class="scroll"><table><thead>'+tr(header,'th')+'</thead><tbody>'+''.join(
        tr(row,'td') for row in body)+'</tbody></table></div>'


def link(f,caption):
    return f'<a href="{escape(f)}">{caption}</a>'


def run(out):
    d=read(out/'decision.json')
    assert not d['propose']
    valid=read(out/'verified.json')
    assert valid['decision']==sha(out/'decision.json')
    cert=read(out/'certificate.json')
    assert all(cert[r]['rules_out_five_pct'] for r in LABEL)
    rows={(int(t['i']),t['arm']):t for t in table(out/'images.csv')}
    ops=table(out/'measured.csv')
    pair={(t['batch'],t['arm'],t['order']):t for t in table(out/'pairs.csv')}
    sections=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一词池的算量边界 · CIFAR-10</title><style>
body{font:16px/1.7 system-ui,sans-serif;background:#f5f7f9;color:#142a3a;margin:auto;max-width:1100px;padding:2vh 4vw}
h1,h2{line-height:1.35}h1{font-size:clamp(24px,4vw,38px)}h2{margin-top:2em}
a{color:#08625e;text-underline-offset:.23em}p{max-width:72ch}small,footer{color:#466274}
.scroll{overflow:auto;max-height:70vh;margin:.7em 0}table{border-collapse:separate;border-spacing:0;
width:100%;background:white;font-size:14px;font-variant-numeric:tabular-nums}
td,th{white-space:nowrap;text-align:right;padding:7px 10px;border-bottom:1px solid #e4ebee}
td:first-child,th:first-child{text-align:left}th{background:#16384a;color:white;position:sticky;top:0}
tr:hover td{background:#e4f6f3}details{padding:.6em 0;border-top:1px solid #c6d4dd}
summary{cursor:pointer;font-weight:600}strong{color:#963811}b{color:#076c67}
.bar{background:#e3ebed;width:200px;display:inline-block;text-align:left;line-height:.7}
.bar i{background:#207c78;display:block;height:.7em}.loss i{background:#bb561e}
code{font:12px monospace}footer{padding:2em 0}</style>
<main><small>MBPE　/　2026-12-13　/　全局注意力 · CPU · 不更新参数</small>
<h1>批内补齐减少了，能抵消词表头吗？</h1>
<p><strong>不能。</strong> 开发集上，成本表比同池频次表少付 150 位，但相对原字节仍多算 0.60%。
原配对、原候选池和 768 类头固定时，任何共用 512 个多字节词的方案都无法省到 5%。</p>''']
    sections.append(' · '.join(link(f,x) for f,x in [('../protocol.md','预登记'),('lock.json','拟合锁表'),
                  ('pool.csv','候选池'),('elimination.csv','逐轮删词'),('pairs.csv','费用明细'),
                  ('images.csv','逐图哈希'),('../audit/README.md','独立复算')]))
    sections.append('<h2>实测、上界和要求</h2><p>横条表示相对原字节的百分比幅度，橙色为多算。上界按整数价格证明，只约束原批，不保证可达到。</p>')
    body=[]
    for role in ('dev','fit'):
        q=d['tests'][role]['raw']['save']
        u=cert[role]['upper_saving']
        for title,x in [('实测',q),(link(role+'-price-proof.json','节省上界'),u),('提名门',.05)]:
            body.append((LABEL[role],title,f'{x:+.3%}',
                 '<span class="bar'+(' loss' if x<0 else '')+f'"><i style="width:{abs(x)*2000:.2f}%"></i></span>'))
    sections.append(grid(['身份','口径','节省率','0 至 5%'],body))
    for role in ('dev','fit'):
        summaries=d['roles'][role]
        sections.append(f'<h2>{LABEL[role]} · 实际前反向</h2><p>每批两张图，整头读出，全部补齐付费。G 为十亿次矩阵浮点运算。峰值为显式存活张量。帧包含 14 字节头，末列加一次共享字典。</p>')
        body=[]
        for key,name in NAMES.items():
            r=summaries[key]['normal']
            f=summaries[key]['file']
            body.append((name if key=='raw' else link(key+'.dict',name),ARMS[key],r['valid'],r['pad'],r['paid'],
                       f"{r['head']/1e9:.3f}",f"{r['total']/1e9:.3f}",f"{r['peak']/2**20:.2f}",
                       f['frame'],f['side'],f['shared']))
        sections.append(grid(['表示','头宽','有效','补齐','实付','头 G','总 G','峰 MiB','帧 B','字典 B','合 B'],body))
        sections.append('<p>按 B2 选词相对各对照的节省，正值有利。区间在固定表下重抽原 B2。换批只轮换右列，同一组图。均值列为期望费用之比。极值只对开发集共同配对求界。</p>')
        body=[]
        for a,j in d['tests'][role].items():
            extremes=f"{j['min']['relative_float']:+.2%} 至 {j['max']['relative_float']:+.2%}" if role=='dev' else '—'
            body.append((NAMES[a],f"{j['save']:+.3%}",f"{j['ci'][0]:+.2%} 至 {j['ci'][1]:+.2%}",
                         f"{j['rotate']['relative']:+.3%}",f"{j['all']['relative']:+.3%}",extremes))
        sections.append(grid(['参照','原 B2','95% 区间','换批','均值','相同分组的范围'],body))
        body=[]
        for t in ops:
            if t['role']!=role or t['arm']!='raw':
                continue
            batch=t['name']
            inputs=[pair[batch,k,'normal'] for k in ('freq','cost')]
            f,c=inputs
            diff=int(f['total'])-int(c['total'])
            body.append((batch,f"{t['left']} / {t['right']}",
                  f"{f['nleft']} / {f['nright']}",f"{c['nleft']} / {c['nright']}",
                  int(f['paid'])-int(c['paid']),f'{diff/1e6:+.3f}',
                  ' · '.join(link(f'ops/{batch}-global-{k}.json',v) for k,v in NAMES.items())))
        sections.append('<details'+(' open' if role=='dev' else '')+'><summary>批内长短图与每批算子明细</summary>'+
                        grid(['批','图号','频次位','成本位','省位','省 MFLOP','实测算子原件'],body)+'</details>')
        body=[]
        for i in (range(80,100) if role=='dev' else range(80)):
            row=rows[i,'cost']
            assert len({rows[i,a]['rgb'] for a in NAMES})==1
            body.append((i,'<code title="'+row['rgb']+'">'+row['rgb'][:12]+'</code>',
                        *(link(f'frames/{a}-{i:03d}.bin',rows[i,a]['n']) for a in NAMES),row['floor']))
        sections.append('<details><summary>每图有效位置与实际二进制文件</summary><p>点数字下载帧，点上表表示名取字典。放宽界允许池内所有词同时可用，只作数学下界。</p>'+
                        grid(['图号','RGB SHA 前缀',*NAMES.values(),'放宽界'],body)+'</details>')
    sections.append('<footer>无生成、无画质评分。'+link('../audit/read.py','标准库读端')+' · '+
                    link('certificate.json','费用证书')+' · '+link('by_side.csv','长短图分账')+
                    ' · '+link('activation.csv','非矩阵算子规模')+'</footer></main></html>')
    with (out/'review.html').open('x',encoding='utf8') as f:
        f.write('\n'.join(sections))
    print('linked',len(rows),'frames',len(ops),'batches')
