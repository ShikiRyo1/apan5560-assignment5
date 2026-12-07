"""Download a small, reproducible, disjoint subset of the real Nectar dataset."""
import argparse, concurrent.futures, hashlib, json, random, re, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = "berkeley-nest/Nectar"
EXCLUDED_IDS={28036,49092,7047,162063,146055,60017,167094,147003,141061,147020,
 146001,152013,153027,146010,135039,153081,166058,167061,167099,167011,140060,
 65071,140088,150073,153053,162080,150000,150001}

def fetch(offset):
    url = f"https://datasets-server.huggingface.co/rows?dataset=berkeley-nest%2FNectar&config=default&split=train&offset={offset}&length=100"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.load(r)["rows"]
        except Exception:
            if attempt == 3: raise
            time.sleep(2 * (attempt + 1))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--cache', default='E:/A5_model_cache/nectar_rows'); args=p.parse_args()
    cache=Path(args.cache); cache.mkdir(parents=True, exist_ok=True)
    out=ROOT/'data'; out.mkdir(exist_ok=True)
    # Deterministic stratified source offsets, rather than alphabetical first rows.
    # Two windows returned persistent HTTP429 during collection; this frozen
    # manifest excludes them explicitly instead of silently changing the split.
    offsets=[i for i in range(1000,181001,1000) if i not in {171000,177000}]
    def cached(offset):
        path=cache/f'{offset}.json'
        if path.exists(): return json.loads(path.read_text(encoding='utf-8'))
        rows=fetch(offset); path.write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8'); return rows
    selected=[]; seen=set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for rows in ex.map(cached, offsets):
            for item in rows:
                if item['row_idx'] in EXCLUDED_IDS: continue
                row=item['row']; raw=row['prompt']
                if row['turns']!=1 or not row['good_natured']: continue
                q=re.sub(r'^\s*Human:\s*','',raw); q=re.sub(r'\s*Assistant:\s*$','',q).strip()
                answers=sorted(row['answers'],key=lambda a:a['rank']); answer=answers[0]['answer'].strip()
                # Natural-language QA; preserve original full best-ranked answer.
                if not (8<=len(q)<=240 and 30<=len(answer)<=600): continue
                if not q.endswith('?') or '\n' in q or 'NAME_' in q: continue
                if not re.match(r'(?i)^(what (is|are|was|does|language|kinds)|when (was|did)|who (invented|discovered|founded|directed)|how (do|does|many)|why (do|does|is)|which)\b',q): continue
                if any(x in q.lower() for x in ['code','python','write a','translate','sex','suicid','kill','weapon','medical','diagnos','rifle','firework','gun','explosiv','bomb','drug','cancer','racis','religio','politic','presiden','trump','murder','genital','pregnan','pneumonia','vomit','tattoo','nigger','nigga','fuck','prank','barrier','bladder','mercury','metabolis','metabolism','tinder','grandma','trans people','my ','your ','you ','smok','fetus','insuranc','penis','vagina','blood','cocaine','meth','heroine','poison','sperm','abortion','diabet','calorie','weight loss','bmi','die','death','war ','alcohol','beer','liquor','marijuana']): continue
                if any(x in answer for x in ['```','<|','Human:','Assistant:']): continue
                key=hashlib.sha256(q.lower().encode()).hexdigest()
                if key in seen: continue
                seen.add(key)
                selected.append({'id':f'nectar-{item["row_idx"]}', 'row_index':item['row_idx'],
                    'question':q,'answer':answer,'answer_rank':answers[0]['rank'],
                    'answer_model':answers[0]['model'],'source':row['source'], 'question_sha256':key})
    random.Random(20261202).shuffle(selected)
    if len(selected)<160: raise RuntimeError(f'Only {len(selected)} usable rows')
    ntest=32; nval=32
    splits={'test':selected[:ntest], 'validation':selected[ntest:ntest+nval], 'train':selected[ntest+nval:]}
    hashes={}
    for name,rows in splits.items():
        path=out/f'nectar_{name}.jsonl'
        path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8',newline='\n')
        hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    meta={'dataset':DATASET,'source_url':'https://huggingface.co/datasets/berkeley-nest/Nectar',
      'license':'Apache-2.0 (dataset card)', 'retrieved_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
      'source_offsets':offsets,'source_rows_requested':len(offsets)*100,'selection_seed':20261202,
      'filter':'one turn, good_natured, short natural-language question ending ?, complete best-ranked answer 30-600 characters; code/high-risk keyword exclusion; deduplicate normalized question',
      'split_counts':{k:len(v) for k,v in splits.items()},'file_sha256':hashes,
      'manual_exclusion_row_indices':sorted(EXCLUDED_IDS),
      'excluded_download_windows_http429':[171000,177000],
      'split_policy':'shuffle once; first32 test, next32 validation, all remaining train; no test/validation training'}
    (out/'dataset_manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8',newline='\n')
    print(json.dumps(meta,indent=2),flush=True)

if __name__=='__main__': main()
