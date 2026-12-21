"""LLM の単語単位 activations を「時間窓 avg pooling」して、音楽側 (analysis) の
encoding パイプラインと同じ NPZ 形式に変換する。

MindTransformer の本来の Mode1 は単語 activation を HRF 畳み込みして fMRI に整合させるが、
本研究では音楽側(GTZAN)と同じ枠組み（時間窓 avg pooling + 固定 delay）に揃えたい。
そこで、既に抽出済みの LLM 単語 activations と各単語の onset/offset を使い、
各 run を一定の窓幅・ストライドでスライスし、窓内に onset が入る単語を avg pooling して
「窓ごとに 1 ベクトル」にする。

出力は音楽側 emb_loader が読むのと同じ NPZ:
  keys: 窓ID 配列（例 "lppEN_run1_0.00_10.00"）
  vecs: (n_windows, dim) の avg-pooled embedding
layer × state ごとに 1 ファイル（series 名 = "<series_prefix>-layer<L>-<new_state>"）。

MindTransformer 内部の state 名は本スクリプトで wav2vec 側の LLM ブロック命名規則
(pre-attn-norm / q / k / v / q-with-rope / k-with-rope / attn-out / context /
 post-attn-hidden / pre-ffn-norm / ffn-activated / ffn-output / block-output)
にリネームして出力する。input_hidden_state は前レイヤの block-output と等価
なので出力しない (final_block_output → block-output のみ残す)。

入力:
  outputs/lpp_llms_activations/<sanitized_model>_lpp_en_run-run-<R>_part-*_activations.gz
    = dict{state: ndarray(n_layers, n_words, dim)}   ※ part が複数なら単語方向に連結
  outputs/lpp_llms_activations/onsets_offsets_lpp_en.gz
    = list[run] of tuple(onsets(n_words,), offsets(n_words,))   ※秒

出力:
  <out_root>/<model_key>/lpp_en-emb-window<W>s-stride<S>s-<model_key>-avg-<series>.npz

使い方（mindtransformer_env, cwd=external/MindTransformer）:
  python window_avg_pool_activations.py \
      --model meta-llama/Llama-3.2-1B-Instruct \
      --model_key llama-3.2-1b \
      --series_prefix llama \
      --window_s 10 --stride_s 2 \
      --out_root /gpudata/ssd1/h-sato/fmri2music-alt/data/speech/speech-emb

RoPE の位置の変種 (q/k-with-rope だけを作り直し、他の state は元のモデルキーの npz への symlink):
  事前に extract_llm_activations.py --positions_only で *_word_positions.gz を書いておく。
  # 窓の先頭トークンからの位置で回し直す
  python window_avg_pool_activations.py --model meta-llama/Llama-3.2-1B-Instruct \
      --model_key llama-3.2-1b-winpos --series_prefix llama \
      --rope_position_mode window --link_base_model_key llama-3.2-1b --out_root .../speech-emb
  # 内容を持たない特徴 (固定ランダムベクトルを抽出時と同じ位置で回したもの) に差し替える
  python window_avg_pool_activations.py --model meta-llama/Llama-3.2-1B-Instruct \
      --model_key llama-3.2-1b-randrot --series_prefix llama \
      --rope_source random --random_seed 0 --link_base_model_key llama-3.2-1b --out_root .../speech-emb
"""
import argparse
import glob
import os
import re

import numpy as np
import joblib

ACT_DIR = "outputs/lpp_llms_activations"

# MindTransformer 内部の hook key → 私の研究領域の series 名 (wav2vec-lv60 準拠) 対応。
# ADR-0011 で決めた、window pool スクリプトが唯一の翻訳ポイント。
# ここに無い state は「私の研究領域では扱わない」= npz として出力しない。
# 特に input_hidden_state は前レイヤの block-output と等価なので冗長データとして落とす。
STATE_RENAME = {
    "pre_attn_norm":            "pre-attn-norm",
    "per_head_q":               "q",
    "per_head_k":               "k",
    "per_head_v":               "v",
    "per_head_q_rope":          "q-with-rope",
    "per_head_k_rope":          "k-with-rope",
    "attn_output":              "attn-out",
    "per_head_context_vector": "context",
    "post_attn_hidden_state":   "post-attn-hidden",
    "pre_ffn_norm":             "pre-ffn-norm",
    "ffn_activated_state":      "ffn-activated",
    "ffn_output":               "ffn-output",
    "final_block_output":       "block-output",
}


def sanitize_model(model_name):
    return model_name.replace("/", "_")


def load_run_activations(model_name, run_index_1based):
    """run の全 part を読み、dict{state: (n_layers, n_words_total, dim)} を返す。
    part は単語方向(axis=1)に連結する。"""
    sm = sanitize_model(model_name)
    pattern = os.path.join(
        ACT_DIR, f"{sm}_lpp_en_run-run-{run_index_1based}_part-*_activations.gz"
    )
    paths = sorted(
        glob.glob(pattern),
        key=lambda p: int(re.search(r"part-(\d+)", p).group(1)),
    )
    if not paths:
        raise FileNotFoundError(f"No activation files for run {run_index_1based}: {pattern}")
    parts = [joblib.load(p) for p in paths]
    states = list(parts[0].keys())
    merged = {}
    for state in states:
        arrs = [np.asarray(p[state]) for p in parts]
        merged[state] = np.concatenate(arrs, axis=1)  # (n_layers, n_words_total, dim)
    return merged


def make_windows(run_duration_s, window_s, stride_s):
    """[0, run_duration] を window_s 幅・stride_s 刻みでスライスした (start, end) のリスト。
    末尾は run 終端を超えない範囲。"""
    windows = []
    start = 0.0
    while start + window_s <= run_duration_s + 1e-9:
        windows.append((start, start + window_s))
        start += stride_s
    # 末尾に端数が残り、かつ窓が1つも無い場合の保険
    if not windows and run_duration_s > 0:
        windows.append((0.0, run_duration_s))
    return windows


def window_avg_pool_one_layer_state(layer_word_vecs, onsets, win_start, win_end):
    """窓 [win_start, win_end) に onset が入る単語ベクトルを平均。
    layer_word_vecs: (n_words, dim) / onsets: (n_words,)
    窓内に単語が無ければ None。"""
    mask = (onsets >= win_start) & (onsets < win_end)
    if not np.any(mask):
        return None
    return layer_word_vecs[mask].mean(axis=0)


# --- RoPE の位置を振り直す / 内容を持たない特徴に差し替える (--rope_position_mode / --rope_source) ---
# 抽出器 (extract_llm_activations.py) は q / k を RoPE の前で取り、forward と同じ position_ids
# (2048 トークンの区切りの中の通し番号 = ほぼラン先頭からのトークン番号) で回したものを
# per_head_q_rope / per_head_k_rope として単語ごとに平均している。Llama / Qwen の RoPE は
# linear の後に掛かるので、位置を一律にずらしても attention 以降の state は変わらず、
# 変わるのはこの 2 state だけである。回転は R(a)R(b) = R(a+b) を満たすので、
# 保存済みの単語ベクトル mean_t R(p_t) q_t に R(区切りの offset - s) を掛ければ、
# 「窓の先頭トークン s からの位置」で回したものと厳密に一致する。
ROPE_STATES = ("per_head_q_rope", "per_head_k_rope")
ROPE_POSITION_MODES = ("run", "window")
ROPE_SOURCES = ("activation", "random")


def load_rope_geometry(model_name):
    """モデルの RoPE の inv_freq と head 構成を HF config から作る。

    inv_freq は transformers の ROPE_INIT_FUNCTIONS (モデル本体の rotary_emb と同じ関数) で作る
    ので、llama3 型のスケーリングもそのまま反映される。"""
    from transformers import AutoConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    config = AutoConfig.from_pretrained(model_name)
    rope_scaling = getattr(config, "rope_scaling", None) or {}
    rope_type = rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
    inv_freq, attention_scaling = ROPE_INIT_FUNCTIONS[rope_type](config, "cpu")
    if abs(float(attention_scaling) - 1.0) > 1e-12:
        raise ValueError(f"attention_scaling={attention_scaling} != 1 は未対応 ({model_name})")
    n_heads = config.num_attention_heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // n_heads
    return {
        "inv_freq": inv_freq.double().numpy(),
        "head_dim": int(head_dim),
        "n_heads": {"per_head_q_rope": int(n_heads),
                    "per_head_k_rope": int(getattr(config, "num_key_value_heads", n_heads))},
        "rope_type": rope_type,
    }


def rotate_heads(vecs, delta, inv_freq, n_heads, head_dim):
    """vecs (..., n_heads*head_dim) の各 head の先頭 2*len(inv_freq) 次元を位置 delta だけ回す。

    transformers の apply_rotary_pos_emb と同じ rotate_half の並び (前半と後半がペア)。
    delta は vecs の先頭軸に broadcast できるスカラー / 配列。float64 で計算する。"""
    vecs = np.asarray(vecs, dtype=np.float64)
    lead = vecs.shape[:-1]
    if vecs.shape[-1] != n_heads * head_dim:
        raise ValueError(f"次元 {vecs.shape[-1]} != n_heads*head_dim = {n_heads}*{head_dim}")
    x = vecs.reshape(*lead, n_heads, head_dim)
    rot_dim = 2 * len(inv_freq)
    angles = np.asarray(delta, dtype=np.float64)[..., None] * inv_freq  # (..., rot_dim/2)
    cos = np.concatenate([np.cos(angles), np.cos(angles)], axis=-1)[..., None, :]  # head 軸に broadcast
    sin = np.concatenate([np.sin(angles), np.sin(angles)], axis=-1)[..., None, :]
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    half = rot_dim // 2
    rotate_half = np.concatenate([-x_rot[..., half:], x_rot[..., :half]], axis=-1)
    out = np.concatenate([x_rot * cos + rotate_half * sin, x_pass], axis=-1)
    return out.reshape(*lead, n_heads * head_dim)


def load_run_word_positions(model_name, run_index_1based):
    """extract_llm_activations.py --positions_only が書いた単語ごとのトークン位置を読み、
    単語ごとの「回転の基準になる区切り」と「ラン先頭からの通し位置」を返す。

    区切り r (r>=1) は [BOS] + 前の区切りの末尾 overflow_stride トークン + 続き、という並びなので、
    区切り r のトークン j は前の区切りのトークン j + (max_tokens - overflow_stride - 1) と同じ位置に
    あたる。これを積み上げて区切りごとの offset (通し位置 = position_id + offset) を作る。

    トークンを 1 つも持たない単語 (原コードの照合規則で生じる) は、抽出時に直前の単語のベクトルで
    埋められている (forward fill)。そこでその単語の基準は「ベクトルの元になった単語」に揃える。"""
    sm = sanitize_model(model_name)
    path = os.path.join(ACT_DIR, f"{sm}_lpp_en_run-run-{run_index_1based}_word_positions.gz")
    data = joblib.load(path)
    input_ids, mask, pos_ids = data["input_ids"], data["attention_mask"], data["position_ids"]
    n_rows, length = input_ids.shape
    stride = int(data["overflow_stride"])
    for r in range(n_rows):
        n_valid = int(mask[r].sum())
        if not (mask[r, :n_valid].all() and (pos_ids[r, :n_valid] == np.arange(n_valid)).all()):
            raise ValueError(f"run{run_index_1based} 区切り{r}: position_id がトークン番号と一致しない")
    offsets = np.zeros(n_rows, dtype=np.int64)
    for r in range(1, n_rows):
        # 先頭に特殊トークン (Llama の BOS) が 1 つ付くトークナイザと付かないもの (Qwen) がある
        tail = input_ids[r - 1, length - stride:length]
        heads = [k for k in (0, 1) if (input_ids[r, k:k + stride] == tail).all()]
        if len(heads) != 1:
            raise ValueError(f"run{run_index_1based} 区切り{r}: 先頭の重なりが前の区切りの末尾と一意に一致しない")
        offsets[r] = offsets[r - 1] + (length - stride - heads[0])

    word_tokens = data["word_tokens"]
    n_words = len(word_tokens)
    src_row = np.full(n_words, -1, dtype=np.int64)       # 回転の基準にする区切り
    src_first = np.full(n_words, -1, dtype=np.int64)     # ベクトルの元の単語の先頭トークンの通し位置
    n_split = 0
    last_row, last_first = -1, -1
    for w, tok in enumerate(word_tokens):
        if len(tok):
            rows = np.unique(tok[:, 0])
            if len(rows) > 1:
                n_split += 1  # 区切りをまたぐ単語 (run に高々 1 語)。先頭トークンの区切りで近似する
            last_row = int(tok[0, 0])
            last_first = int((tok[:, 2] + offsets[tok[:, 0]]).min())
        src_row[w], src_first[w] = last_row, last_first
    return {"word_tokens": word_tokens, "offsets": offsets, "src_row": src_row,
            "src_first": src_first, "n_split": n_split, "n_rows": n_rows}


def random_rope_word_vectors(word_tokens, base_vec, inv_freq, n_heads, head_dim):
    """固定ベクトル base_vec を各トークンの position_id で回し、単語ごとに平均する。

    抽出器と同じく、トークンを持たない単語は直前の単語のベクトルで埋め、先頭なら 0 にする。"""
    dim = base_vec.shape[0]
    out = np.zeros((len(word_tokens), dim), dtype=np.float64)
    last = np.zeros(dim, dtype=np.float64)
    for w, tok in enumerate(word_tokens):
        if len(tok):
            rotated = rotate_heads(np.broadcast_to(base_vec, (len(tok), dim)), tok[:, 2], inv_freq, n_heads, head_dim)
            last = rotated.mean(axis=0)
        out[w] = last
    return out


def window_relative_rope_pool(word_vecs, positions, onsets, win_start, win_end, inv_freq, n_heads, head_dim):
    """窓 [win_start, win_end) に onset が入る単語を、窓の先頭トークンからの位置で回し直して平均する。

    s = 窓内の単語 (のベクトルの元の単語) の先頭トークンの通し位置の最小値。単語ベクトルは区切り内の
    position_id で回っているので、R(区切りの offset - s) を掛けると通し位置 - s で回したものになる。"""
    mask = (onsets >= win_start) & (onsets < win_end)
    if not np.any(mask):
        return None
    idx = np.flatnonzero(mask)
    s = positions["src_first"][idx].min()
    delta = positions["offsets"][positions["src_row"][idx]] - s
    rotated = rotate_heads(word_vecs[idx], delta, inv_freq, n_heads, head_dim)
    return rotated.mean(axis=0)


def link_unchanged_series(base_model_key, model_key, win_label, out_root, changed_states):
    """変種のモデルキーに、変えない state の npz を元モデルの npz への相対 symlink として置く。"""
    base_dir = os.path.join(out_root, base_model_key)
    out_dir = os.path.join(out_root, model_key)
    prefix = f"lpp_en-emb-{win_label}-{base_model_key}-avg-"
    n_linked = 0
    for path in sorted(glob.glob(os.path.join(base_dir, prefix + "*.npz"))):
        series = os.path.basename(path)[len(prefix):-len(".npz")]
        if any(series.endswith(f"-{state}") for state in changed_states):
            continue
        dst = os.path.join(out_dir, f"lpp_en-emb-{win_label}-{model_key}-avg-{series}.npz")
        if os.path.lexists(dst):
            continue
        os.symlink(os.path.relpath(path, out_dir), dst)
        n_linked += 1
    print(f"linked {n_linked} unchanged series from {base_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--model_key", default="llama-3.2-1b",
                        help="出力ディレクトリ・NPZ ファイル名に使う短いキー")
    parser.add_argument("--series_prefix", default=None,
                        help="series 名の prefix（例: llama, gemma, mistral, qwen, gpt-oss）。"
                             "省略時は model_key の最初のハイフンより前を使う（llama-3.2-1b → llama）。")
    parser.add_argument("--window_s", type=float, default=10.0)
    parser.add_argument("--stride_s", type=float, default=2.0)
    parser.add_argument("--out_root", required=True,
                        help="出力ルート（例 data/speech/speech-emb）")
    parser.add_argument("--states", nargs="*", default=None,
                        help="抽出する MindTransformer 内部 state 名（既定: STATE_RENAME 全キー）")
    parser.add_argument("--rope_position_mode", choices=ROPE_POSITION_MODES, default="run",
                        help="q/k-with-rope の回転位置。run = 抽出時の position_ids のまま (既定、従来と同一)、"
                             "window = 窓の先頭トークンからの位置で回し直す。")
    parser.add_argument("--rope_source", choices=ROPE_SOURCES, default="activation",
                        help="q/k-with-rope の中身。activation = 抽出した q/k (既定)、"
                             "random = 全トークン共通の固定ランダムベクトル (内容を持たない特徴) を回したもの。")
    parser.add_argument("--random_seed", type=int, default=0,
                        help="--rope_source random の固定ベクトルの seed。全層で同じベクトルを使う。")
    parser.add_argument("--link_base_model_key", default=None,
                        help="変種 (rope_position_mode != run または rope_source != activation) で、"
                             "q/k-with-rope 以外の state をこのモデルキーの npz への symlink で埋める。")
    args = parser.parse_args()

    series_prefix = args.series_prefix or args.model_key.split("-", 1)[0]
    is_variant = args.rope_position_mode != "run" or args.rope_source != "activation"
    if is_variant:
        # 変種では q/k-with-rope だけを作る (他の state は回転の影響を受けないので元の npz を使う)
        if args.states is not None and set(args.states) - set(ROPE_STATES):
            raise SystemExit(f"変種で作れるのは {ROPE_STATES} だけ")
        args.states = list(args.states or ROPE_STATES)
        if args.link_base_model_key in (None, args.model_key):
            raise SystemExit("変種は元と別の --model_key と、--link_base_model_key (元のモデルキー) が必要")
        geometry = load_rope_geometry(args.model)
        print(f"RoPE: type={geometry['rope_type']}, head_dim={geometry['head_dim']}, "
              f"heads={geometry['n_heads']}, bands={len(geometry['inv_freq'])}")
        rng = np.random.default_rng(args.random_seed)
        random_base = {}  # state -> 固定ベクトル (run をまたいで同じものを使う)

    # onsets/offsets（run別）
    oo = joblib.load(os.path.join(ACT_DIR, "onsets_offsets_lpp_en.gz"))
    n_runs = len(oo)
    print(f"runs: {n_runs}")

    out_dir = os.path.join(args.out_root, args.model_key)
    os.makedirs(out_dir, exist_ok=True)

    # window/stride のラベル（音楽の "window10s-stride1_5s" に倣い、小数点は _ に）
    def fmt(x):
        return (f"{x:g}").replace(".", "_")
    win_label = f"window{fmt(args.window_s)}s-stride{fmt(args.stride_s)}s"

    # series ごとに「全 run の窓」を貯めて 1 NPZ に保存する。
    # series = "<series_prefix>-layer<L>-<new_state>"（new_state は STATE_RENAME 経由）。
    # 抽出済み activation の内部 key は snake_case（例 per_head_q）だが、出力 series 名は
    # wav2vec 側と揃えた kebab-case（例 q）にリネームする。ここが唯一の翻訳ポイント。
    # まず全 run を走査して、(new_state, layer) -> {keys:[], vecs:[]} を構築。
    accum = {}  # (new_state, layer) -> (keys list, vecs list)
    states_to_use = args.states  # None なら STATE_RENAME のキー全部を使う

    for run_i in range(n_runs):
        run_1 = run_i + 1
        onsets = np.asarray(oo[run_i][0], dtype=float)   # (n_words,)
        offsets = np.asarray(oo[run_i][1], dtype=float)
        run_duration = float(offsets.max())
        acts = load_run_activations(args.model, run_1)
        if states_to_use is None:
            # STATE_RENAME に含まれ、かつ activations にも存在するキーだけ採用。
            states_to_use = [k for k in STATE_RENAME.keys() if k in acts]
            skipped = [k for k in acts.keys() if k not in STATE_RENAME]
            if skipped:
                print(f"  (skip: STATE_RENAME に無い state を出力しない) {sorted(skipped)}")
            missing = [k for k in STATE_RENAME.keys() if k not in acts]
            if missing:
                print(f"  (info: activation に無い state) {sorted(missing)}")
        # 単語数の整合チェック
        any_state = states_to_use[0]
        n_layers, n_words, _ = np.asarray(acts[any_state]).shape
        if n_words != len(onsets):
            raise ValueError(
                f"run{run_1}: activation 単語数 {n_words} != onsets 数 {len(onsets)}"
            )
        windows = make_windows(run_duration, args.window_s, args.stride_s)
        print(f"  run{run_1}: dur={run_duration:.1f}s, words={n_words}, windows={len(windows)}")
        if is_variant:
            positions = load_run_word_positions(args.model, run_1)
            if len(positions["word_tokens"]) != n_words:
                raise ValueError(f"run{run_1}: word_positions の単語数 {len(positions['word_tokens'])} != {n_words}")
            print(f"    rows={positions['n_rows']}, row offsets={positions['offsets'].tolist()}, "
                  f"split words={positions['n_split']}")

        for state in states_to_use:
            new_state = STATE_RENAME[state]  # 内部 key → 出力 state 名（KeyError なら STATE_RENAME 未登録）
            arr = np.asarray(acts[state])  # (n_layers, n_words, dim)
            if is_variant:
                n_heads, head_dim = geometry["n_heads"][state], geometry["head_dim"]
                if args.rope_source == "random":
                    # 内容を持たない特徴: 固定ベクトルを抽出時と同じ position_ids で回して単語平均する。
                    # 全層で同じベクトル・同じ位置なので、単語ベクトルは層によらず同一になる。
                    if state not in random_base:
                        random_base[state] = rng.standard_normal(arr.shape[2])
                    random_words = random_rope_word_vectors(
                        positions["word_tokens"], random_base[state], geometry["inv_freq"], n_heads, head_dim)
            for layer in range(arr.shape[0]):
                lw = arr[layer]  # (n_words, dim)
                if is_variant and args.rope_source == "random":
                    lw = random_words
                key0 = (new_state, layer)
                if key0 not in accum:
                    accum[key0] = ([], [])
                for (ws, we) in windows:
                    if is_variant and args.rope_position_mode == "window":
                        vec = window_relative_rope_pool(lw, positions, onsets, ws, we,
                                                        geometry["inv_freq"], n_heads, head_dim)
                    else:
                        vec = window_avg_pool_one_layer_state(lw, onsets, ws, we)
                    if vec is None:
                        continue  # 単語が無い窓はスキップ（fMRI 側もこの窓IDは作らない）
                    win_id = f"lppEN_run{run_1}_{ws:.2f}_{we:.2f}"
                    accum[key0][0].append(win_id)
                    accum[key0][1].append(vec.astype(np.float32))

    # 保存
    n_saved = 0
    for (new_state, layer), (keys, vecs) in accum.items():
        if not keys:
            continue
        series = f"{series_prefix}-layer{layer}-{new_state}"
        fname = f"lpp_en-emb-{win_label}-{args.model_key}-avg-{series}.npz"
        out_path = os.path.join(out_dir, fname)
        np.savez(
            out_path,
            keys=np.array(keys, dtype=object),
            vecs=np.stack(vecs, axis=0),
        )
        n_saved += 1
    print(f"saved {n_saved} npz files to {out_dir}")
    if is_variant:
        changed = [STATE_RENAME[s] for s in args.states]
        link_unchanged_series(args.link_base_model_key, args.model_key, win_label, args.out_root, changed)


if __name__ == "__main__":
    main()
