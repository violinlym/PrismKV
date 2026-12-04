"""SQLite Experiment Database & Incremental Auto-Scanner for the 5-Model KV Compression Campaign.

Maintains `paper_eval/dashboard/eval_tracker.db` with:
  - models          : 5 looped-transformer models & specs
  - eval_runs       : (model, dataset, method) progress, verified score, delta vs Full KV, exact payload, live%
  - serving_metrics : single-A100 serving concurrency (B_max), throughput (tok/s), speedup, TPOT
  - sync_log        : 10-minute historical progress snapshots + active GPU telemetry

Incremental caching: re-scores a directory ONLY when file count or latest mtime changes (<0.5s refresh, 0 GPU!).
"""
import csv
import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

DASH_DIR = Path(__file__).resolve().parent
EVAL_DIR = DASH_DIR.parent
SYS_DIR = EVAL_DIR.parent
sys.path.insert(0, str(EVAL_DIR))

from datasets import RESULTS_ROOT, load_dataset as load_orig_dataset, score_dataset_records as score_orig_records
from extended_datasets import load_extended_dataset, score_extended_records

DB_PATH = DASH_DIR / 'eval_tracker.db'
TZ_CN = timezone(timedelta(hours=8))

# 5-Model Campaign Registry
MODELS_SPEC = [
    dict(
        model_id='Ouro-1.4B',
        role='主模型 1 (Base)',
        arch='24L × 4 Loops | 16 MHA × 128 | 64K',
        results_dir=str(RESULTS_ROOT),
        datasets=[
            'gsm8k', 'math500', 'mbpp_plus', 'ruler16k', 'ruler32k', 'longbench',
            'arc_c', 'math_level5', 'bbh', 'longbench_v2',
            'ruler16k_full', 'ruler32k_full', 'longbench_v1_full',
        ],
    ),
    dict(
        model_id='Ouro-2.6B',
        role='主模型 2 (Base, 48L)',
        arch='48L × 4 Loops | 16 MHA × 128 | 64K',
        results_dir=str(EVAL_DIR / 'results_ouro_2.6b'),
        datasets=[
            'gsm8k', 'math500', 'mbpp_plus', 'ruler16k', 'ruler32k', 'longbench',
            'arc_c', 'math_level5', 'bbh', 'longbench_v2',
            'ruler16k_full', 'ruler32k_full', 'longbench_v1_full',
        ],
    ),
    dict(
        model_id='Ouro-1.4B-Thinking',
        role='推理专项 (Thinking)',
        arch='24L × 4 Loops | <think> CoT | 推理+代码 5 集',
        results_dir=str(EVAL_DIR / 'results_ouro_1.4b_thinking'),
        datasets=['gsm8k', 'math500', 'mbpp_plus', 'math_level5', 'arc_c'],
    ),
    dict(
        model_id='Ouro-2.6B-Thinking',
        role='推理专项 (Thinking, 48L)',
        arch='48L × 4 Loops | <think> CoT | 推理+代码 5 集',
        results_dir=str(EVAL_DIR / 'results_ouro_2.6b_thinking'),
        datasets=['gsm8k', 'math500', 'mbpp_plus', 'math_level5', 'arc_c'],
    ),
    dict(
        model_id='Huginn-3.5B',
        role='跨架构泛化 (32 Loops)',
        arch='2 Pre + 4×32 Core + 2 Coda | 55H×96 | 4K',
        results_dir=str(EVAL_DIR / 'results_huginn_3.5b'),
        datasets=['gsm8k', 'math500', 'mbpp_plus', 'arc_c'],
    ),
]

DATASET_META = {
    'gsm8k':             dict(label='GSM8K',             group='Orig-6', total=1319, is_orig=True,  is_long=False),
    'math500':           dict(label='MATH-500',          group='Orig-6', total=500,  is_orig=True,  is_long=False),
    'mbpp_plus':         dict(label='MBPP+',             group='Orig-6', total=378,  is_orig=True,  is_long=False),
    'ruler16k':          dict(label='RULER-16K',         group='Orig-6', total=130,  is_orig=True,  is_long=True),
    'ruler32k':          dict(label='RULER-32K',         group='Orig-6', total=130,  is_orig=True,  is_long=True),
    'longbench':         dict(label='LongBench',         group='Orig-6', total=64,   is_orig=True,  is_long=True),
    'arc_c':             dict(label='ARC-C',             group='Ext-7',  total=1172, is_orig=False, is_long=False),
    'math_level5':       dict(label='MATH Level 5',      group='Ext-7',  total=1324, is_orig=False, is_long=False),
    'bbh':               dict(label='BBH (27 tasks)',    group='Ext-7',  total=6511, is_orig=False, is_long=False),
    'longbench_v2':      dict(label='LongBench-v2 ≤64K', group='Ext-7',  total=176,  is_orig=False, is_long=True),
    'ruler16k_full':     dict(label='RULER-16K Full',    group='Ext-7',  total=1300, is_orig=False, is_long=True),
    'ruler32k_full':     dict(label='RULER-32K Full',    group='Ext-7',  total=1300, is_orig=False, is_long=True),
    'longbench_v1_full': dict(label='LongBench-v1 Full', group='Ext-7',  total=4709, is_orig=False, is_long=True),
}

# Exact Main Methods (External Baselines + Clean Unified Final Prototype Slots — ZERO legacy v1/v2/v3 rows!)
METHODS_SPEC = [
    # (method_id, label, tier, target_comp_pct, is_ours, sort_order)
    ('full',              'Full KV',                            '0%',        0.0,  False, 1),
    # 50% (2x)
    ('h2o',               'H2O (50%)',                          '50%',      50.0,  False, 10),
    ('snapkv_d',          'SnapKV-D (50%)',                     '50%',      50.0,  False, 11),
    ('rkv',               'R-KV (50%)',                         '50%',      50.0,  False, 12),
    ('triattention',      'TriAttention (50%)',                 '50%',      50.0,  False, 13),
    ('fts',               'FTS (50%)',                          '50%',      50.0,  False, 14),
    ('head_a2kv_v4_50',   'PrismKV (50%)',                      '50%',      50.0,  True,  16),
    # 75% (4x)
    ('first_loop',        'First Loop (75%)',                   '75%',      75.0,  False, 20),
    ('last_loop',         'Last Loop (75%)',                    '75%',      75.0,  False, 21),
    ('averaged',          'Averaged (75%)',                     '75%',      75.0,  False, 22),
    ('h2o_75',            'H2O (75%)',                          '75%',      75.0,  False, 23),
    ('snapkv_d_75',       'SnapKV-D (75%)',                     '75%',      75.0,  False, 24),
    ('rkv_75',            'R-KV (75%)',                         '75%',      75.0,  False, 25),
    ('triattention_75',   'TriAttention (75%)',                 '75%',      75.0,  False, 26),
    ('head_a2kv_v4_75',   'PrismKV (75%)',                      '75%',      75.0,  True,  28),
    # Aligned Protocol A (FlashLoop)
    ('flashloop',         'FlashLoop (4-bit)',                  'flashloop', None, False, 30),
    ('fl_v4_champ',       'PrismKV [FlashLoop-match]',          'flashloop', None, True,  32),
    # Aligned Protocol B (LoopKV-M)
    ('loopkv_m',          'LoopKV-M (arXiv:2611.04137)',        'loopkv',    None, False, 40),
    ('loopkv_v4_champ',   'PrismKV [LoopKV-match]',             'loopkv',    None, True,  42),
    # Long-Context Lossless Compression Frontier Sweep (shown only when run exists on disk)
    ('head_a2kv_v4_80',   'PrismKV (80% / 5.0×)',               'extreme',  80.0,  True,  50),
    ('head_a2kv_v4_825',  'PrismKV (82.5% / 5.7×)',             'extreme',  82.5,  True,  51),
    ('head_a2kv_v4_85',   'PrismKV (85% / 6.7×)',               'extreme',  85.0,  True,  52),
    ('head_a2kv_v4_875',  'PrismKV (87.5% / 8.0×)',             'extreme',  87.5,  True,  53),
    ('head_a2kv_v4_90',   'PrismKV (90% / 10×)',                'extreme',  90.0,  True,  54),
]

PAPER_MATRIX_MAP = {
    'full': 'Full KV',
    'h2o': 'H2O',
    'snapkv_d': 'SnapKV-D',
    'rkv': 'R-KV',
    'triattention': 'TriAttention',
    'fts': 'FTS',
    'first_loop': 'first-loop reuse',
    'last_loop': 'last-loop reuse',
    'averaged': 'averaged',
}

_DATASET_ITEMS_CACHE: dict[str, list[dict]] = {}


def _get_items(ds: str) -> list[dict]:
    if ds not in _DATASET_ITEMS_CACHE:
        meta = DATASET_META[ds]
        _DATASET_ITEMS_CACHE[ds] = load_orig_dataset(ds) if meta['is_orig'] else load_extended_dataset(ds, lb2_mode='direct_tail')
    return _DATASET_ITEMS_CACHE[ds]


def init_db(conn: sqlite3.Connection):
    conn.executescript("""
    PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS models (
        model_id TEXT PRIMARY KEY,
        role TEXT,
        arch TEXT,
        results_dir TEXT,
        datasets_json TEXT,
        done_items INTEGER DEFAULT 0,
        total_items INTEGER DEFAULT 0,
        done_cells INTEGER DEFAULT 0,
        total_cells INTEGER DEFAULT 0,
        status TEXT DEFAULT 'queued',
        updated_at TEXT
    );
    CREATE TABLE IF NOT EXISTS eval_runs (
        model_id TEXT,
        dataset TEXT,
        method TEXT,
        label TEXT,
        tier TEXT,
        target_comp_pct REAL,
        is_ours INTEGER,
        sort_order INTEGER,
        done INTEGER DEFAULT 0,
        total INTEGER DEFAULT 0,
        pct REAL DEFAULT 0.0,
        score REAL,
        delta_vs_full REAL,
        avg_pre_pld REAL,
        avg_end_pld REAL,
        comp_pct REAL,
        avg_live_pct REAL,
        status TEXT DEFAULT 'queued',
        src_count INTEGER DEFAULT -1,
        src_mtime REAL DEFAULT 0.0,
        updated_at TEXT,
        PRIMARY KEY (model_id, dataset, method)
    );
    CREATE TABLE IF NOT EXISTS serving_metrics (
        source TEXT,
        model_id TEXT,
        context_len INTEGER,
        method TEXT,
        comp_label TEXT,
        b_max INTEGER,
        conc_mult REAL,
        peak_tok_s REAL,
        tput_speedup REAL,
        b1_tpot_ms REAL,
        peak_tpot_ms REAL,
        avg_live_pct REAL,
        kv_mb REAL,
        peak_mb REAL,
        updated_at TEXT,
        PRIMARY KEY (source, model_id, context_len, method)
    );
    CREATE TABLE IF NOT EXISTS sync_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT,
        total_done_items INTEGER,
        total_planned_items INTEGER,
        done_cells INTEGER,
        total_cells INTEGER,
        gpu_util_avg REAL,
        active_summary TEXT
    );
    """)
    conn.commit()


def query_gpus() -> list[dict]:
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw',
             '--format=csv,noheader,nounits'],
            text=True, timeout=5,
        )
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 7:
                gpus.append(dict(
                    index=int(parts[0]),
                    name=parts[1].replace('NVIDIA ', ''),
                    util=float(parts[2]),
                    mem_used=int(float(parts[3])),
                    mem_total=int(float(parts[4])),
                    temp=int(float(parts[5])),
                    power=round(float(parts[6]), 1),
                ))
        return gpus
    except Exception:
        return []


def query_active_jobs() -> list[str]:
    try:
        out = subprocess.check_output(['ps', '-eo', 'args'], text=True, timeout=3)
        jobs = set()
        for line in out.splitlines():
            if 'paper_eval/' in line and ('run_' in line or 'bench_' in line or 'profile_' in line or 'huginn_' in line or 'calibrate_' in line):
                if '--worker ' in line:
                    continue
                idx = line.find('paper_eval/')
                jobs.add(line[idx:].strip())
        return sorted(jobs)
    except Exception:
        return []


def _scan_dir_meta(mdir: Path) -> tuple[int, float]:
    if not mdir.exists():
        return 0, 0.0
    cnt = 0
    max_mt = 0.0
    try:
        with os.scandir(mdir) as it:
            for e in it:
                if e.name.endswith('.json'):
                    cnt += 1
                    st = e.stat()
                    if st.st_mtime > max_mt:
                        max_mt = st.st_mtime
    except Exception:
        pass
    return cnt, max_mt


def _score_live_dir(ds: str, mdir: Path) -> dict:
    items = _get_items(ds)
    recs = {}
    for p in sorted(mdir.glob('*.json')):
        try:
            recs[int(p.stem)] = json.loads(p.read_text())
        except Exception:
            continue
    if not recs:
        return dict(done=0, score=None, pre_pld=None, end_pld=None, live=None)

    meta = DATASET_META[ds]
    sc = score_orig_records(ds, items, recs) if meta['is_orig'] else score_extended_records(ds, items, recs)
    score_v = round(float(sc['score']), 2) if sc.get('score') is not None else None

    pre_vals = [float(r['actual_pre_payload']) for r in recs.values() if r.get('actual_pre_payload') is not None]
    end_vals = [float(r['actual_end_payload']) for r in recs.values() if r.get('actual_end_payload') is not None]
    if not pre_vals:
        pre_vals = [float(r['flash_pre_br']) for r in recs.values() if r.get('flash_pre_br') is not None]
    if not end_vals:
        end_vals = [float(r['flash_fin_br']) for r in recs.values() if r.get('flash_fin_br') is not None]
    lv_vals = [float(r['end_live_pct']) for r in recs.values() if r.get('end_live_pct') is not None]

    return dict(
        done=len(recs),
        score=score_v,
        pre_pld=round(sum(pre_vals) / len(pre_vals), 4) if pre_vals else None,
        end_pld=round(sum(end_vals) / len(end_vals), 4) if end_vals else None,
        live=round(sum(lv_vals) / len(lv_vals), 1) if lv_vals else None,
    )


def _sync_serving_metrics(conn: sqlite3.Connection, now_s: str):
    # Strictly show ONLY our latest unified prototype serving benchmark (ZERO legacy v1/v3 serving rows!)
    conn.execute("DELETE FROM serving_metrics")
    v4_srv = EVAL_DIR / 'V4_SERVING_BENCHMARK.json'
    if v4_srv.exists():
        try:
            d = json.loads(v4_srv.read_text())
            for ctx_s, arms in d.items():
                ctx = int(ctx_s)
                for m, r in arms.items():
                    if r.get('status') == 'OOM':
                        conn.execute(
                            "INSERT OR REPLACE INTO serving_metrics VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            ('v4_serving', 'Ouro-1.4B', ctx, m, m, 0, 0.0, 0.0, 0.0, None, None, None, None, None, now_s),
                        )
                    else:
                        kp = r.get('k_pct')
                        clbl = f'{m} (K={kp}%)' if kp is not None and 'full' not in m else m
                        conn.execute(
                            "INSERT OR REPLACE INTO serving_metrics VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (
                                'v4_serving', 'Ouro-1.4B', ctx, m, clbl,
                                int(r.get('b_max', 0)), r.get('conc_mult'),
                                r.get('decode_tok_s'), r.get('tput_speedup'),
                                r.get('b1_tpot_ms'), r.get('tpot_ms'),
                                r.get('avg_live_pct'), r.get('kv_mb'), r.get('peak_mb'), now_s,
                            ),
                        )
        except Exception:
            pass


def sync_db(force_rescore: bool = False) -> dict:
    t0 = time.perf_counter()
    now_s = datetime.now(TZ_CN).strftime('%Y-%m-%d %H:%M:%S')
    conn = sqlite3.connect(DB_PATH, timeout=30)
    init_db(conn)

    # Load frozen Original-6 summaries for Ouro-1.4B
    pm_methods = {}
    pm_path = EVAL_DIR / 'PAPER_MATRIX_SUMMARY.json'
    if pm_path.exists():
        pm_methods = json.loads(pm_path.read_text()).get('methods', {})
    fl_datasets = {}
    fl_path = EVAL_DIR / 'FLASHLOOP_PROTOCOL_A_SUMMARY.json'
    if fl_path.exists():
        fl_datasets = json.loads(fl_path.read_text()).get('datasets', {})

    # Purge any legacy method rows no longer in METHODS_SPEC
    valid_methods = [m[0] for m in METHODS_SPEC]
    placeholders = ','.join('?' for _ in valid_methods)
    conn.execute(f"DELETE FROM eval_runs WHERE method NOT IN ({placeholders})", valid_methods)

    # Read existing cache keys (src_count, src_mtime)
    existing = {}
    for row in conn.execute("SELECT model_id, dataset, method, src_count, src_mtime, done, score, avg_pre_pld, avg_end_pld, avg_live_pct FROM eval_runs"):
        existing[(row[0], row[1], row[2])] = row[3:]

    grand_done_items = 0
    grand_total_items = 0
    grand_done_cells = 0
    grand_total_cells = 0

    for mspec in MODELS_SPEC:
        mid = mspec['model_id']
        rroot = Path(mspec['results_dir'])
        ds_list = mspec['datasets']
        m_done_items = 0
        m_total_items = 0
        m_done_cells = 0
        m_total_cells = 0

        # Track Full KV score per dataset for delta_vs_full
        full_scores: dict[str, float] = {}

        # First pass: determine Full KV scores & populate every cell
        cell_rows = []
        for ds in ds_list:
            dmeta = DATASET_META[ds]
            tot = dmeta['total']
            for meth, label, tier, tgt_comp, is_ours, sorder in METHODS_SPEC:
                # Extreme sweep only applies to long-context haystack benchmarks on Base models
                if tier == 'extreme':
                    if (not dmeta['is_long']) or ('Thinking' in mid) or (mid == 'Huginn-3.5B'):
                        continue
                    if not (rroot / ds / meth).exists():
                        continue

                mdir = rroot / ds / meth
                cnt, max_mt = _scan_dir_meta(mdir)
                key = (mid, ds, meth)

                done = 0
                score = None
                pre_pld = None
                end_pld = None
                live = None
                used_frozen = False

                # Check frozen Original-6 summaries for external baselines on Ouro-1.4B when live dir is absent or smaller
                if mid == 'Ouro-1.4B' and dmeta['is_orig']:
                    if meth == 'flashloop' and ds in fl_datasets and cnt < tot:
                        fr = fl_datasets[ds].get('flashloop', {})
                        if fr.get('done', 0) >= cnt:
                            done = int(fr['done'])
                            score = round(float(fr['score']), 2)
                            pre_pld = round(float(fr['pre_payload']), 4) if fr.get('pre_payload') is not None else None
                            end_pld = round(float(fr['final_payload']), 4) if fr.get('final_payload') is not None else None
                            live = 100.0
                            used_frozen = True
                    elif meth in PAPER_MATRIX_MAP and cnt < tot:
                        pm_k = PAPER_MATRIX_MAP[meth]
                        pr = pm_methods.get(pm_k, {}).get(ds)
                        if pr and pr.get('done', 0) >= cnt:
                            done = int(pr['done'])
                            score = round(float(pr['score']), 2)
                            if meth == 'full':
                                pre_pld, end_pld, live = 1.0, 1.0, 100.0
                            elif tier == '50%':
                                pre_pld, end_pld = 0.5, 0.5
                            elif tier == '75%':
                                pre_pld, end_pld = 0.25, 0.25
                            used_frozen = True

                if not used_frozen and cnt > 0:
                    prev = existing.get(key)
                    if (not force_rescore) and prev is not None and prev[0] == cnt and abs(prev[1] - max_mt) < 1e-3:
                        done, score, pre_pld, end_pld, live = prev[2], prev[3], prev[4], prev[5], prev[6]
                    else:
                        sc_r = _score_live_dir(ds, mdir)
                        done = sc_r['done']
                        score = sc_r['score']
                        pre_pld = sc_r['pre_pld']
                        end_pld = sc_r['end_pld']
                        live = sc_r['live']
                        if meth == 'full':
                            pre_pld, end_pld, live = 1.0, 1.0, 100.0
                        elif meth in ('h2o', 'snapkv_d', 'rkv', 'triattention', 'fts'):
                            pre_pld = pre_pld or 0.5
                            end_pld = end_pld or 0.5
                        elif meth in ('first_loop', 'last_loop', 'averaged', 'h2o_75', 'snapkv_d_75', 'rkv_75', 'triattention_75'):
                            pre_pld = pre_pld or 0.25
                            end_pld = end_pld or 0.25
                        elif meth in ('loopkv_m', 'flashloop') and live is None:
                            live = 100.0

                if meth == 'full' and score is not None and done >= tot:
                    full_scores[ds] = score

                pct = round(100.0 * min(done, tot) / max(1, tot), 1)
                status = 'done' if done >= tot else ('running' if done > 0 else 'queued')
                comp_pct = round(100.0 * (1.0 - end_pld), 1) if end_pld is not None else tgt_comp

                if tier != 'extreme':
                    m_total_items += tot
                    m_done_items += min(done, tot)
                    m_total_cells += 1
                    if done >= tot:
                        m_done_cells += 1

                cell_rows.append((
                    mid, ds, meth, label, tier, tgt_comp, 1 if is_ours else 0, sorder,
                    done, tot, pct, score, None, pre_pld, end_pld, comp_pct, live,
                    status, -2 if used_frozen else cnt, max_mt, now_s,
                ))

        # Fill delta_vs_full & upsert into SQLite
        final_rows = []
        for row in cell_rows:
            r = list(row)
            ds, meth, score = r[1], r[2], r[11]
            if meth != 'full' and score is not None and ds in full_scores:
                r[12] = round(score - full_scores[ds], 2)
            elif meth == 'full' and score is not None:
                r[12] = 0.0
            final_rows.append(tuple(r))

        conn.executemany(
            "INSERT OR REPLACE INTO eval_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            final_rows,
        )

        m_status = 'done' if (m_total_cells > 0 and m_done_cells >= m_total_cells) else ('running' if m_done_items > 0 else 'queued')
        conn.execute(
            "INSERT OR REPLACE INTO models VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (mid, mspec['role'], mspec['arch'], mspec['results_dir'], json.dumps(ds_list),
             m_done_items, m_total_items, m_done_cells, m_total_cells, m_status, now_s),
        )
        grand_done_items += m_done_items
        grand_total_items += m_total_items
        grand_done_cells += m_done_cells
        grand_total_cells += m_total_cells

    _sync_serving_metrics(conn, now_s)

    gpus = query_gpus()
    avg_util = round(sum(g['util'] for g in gpus) / len(gpus), 1) if gpus else 0.0
    jobs = query_active_jobs()
    conn.execute(
        "INSERT INTO sync_log (ts, total_done_items, total_planned_items, done_cells, total_cells, gpu_util_avg, active_summary) VALUES (?,?,?,?,?,?,?)",
        (now_s, grand_done_items, grand_total_items, grand_done_cells, grand_total_cells, avg_util, ' | '.join(jobs[:3])),
    )
    conn.commit()
    conn.close()
    return dict(
        ts=now_s, elapsed_s=round(time.perf_counter() - t0, 2),
        done_items=grand_done_items, total_items=grand_total_items,
        done_cells=grand_done_cells, total_cells=grand_total_cells,
    )


def build_novelty_payload() -> dict:
    """Assemble Motivation probes (M1 KL Asymmetry, Layer Reversal, M2 Iso-Memory) — ZERO legacy prototype sweeps!"""
    out: dict = {}
    mot_p = EVAL_DIR / 'NOVELTY_MOTIVATION_SUMMARY.json'
    if mot_p.exists():
        try:
            out.update(json.loads(mot_p.read_text()))
        except Exception:
            pass
    m2_p = EVAL_DIR / 'M2_ISO_MEMORY_PROOF_8GPU.json'
    if m2_p.exists():
        try:
            out['probe_m2_iso_memory'] = json.loads(m2_p.read_text())
        except Exception:
            pass
    return out


if __name__ == '__main__':
    res = sync_db(force_rescore='--force' in sys.argv)
    print(json.dumps(res, ensure_ascii=False))
